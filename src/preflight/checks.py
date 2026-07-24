"""Individual audit checks.

Each check is a plain function taking a :class:`CheckContext` and returning a
list of :class:`Finding`. They are registered in ``CHECKS`` and run in order by
``preflight.core.audit``. Adding a new check means writing a function and
decorating it with ``@register`` — nothing else changes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd
from scipy import stats as scipy_stats

from .models import Finding
from .stats import (
    auc_numeric_vs_binary,
    is_categorical_like,
    is_id_like,
    purity_categorical_vs_target,
    purity_is_trustworthy,
    spearman_abs,
)


@dataclass
class Thresholds:
    """Tunable cut-offs. Defaults are deliberately conservative: a flagged
    feature should be genuinely suspicious, not merely useful."""

    leakage_auc: float = 0.97
    leakage_purity: float = 0.98
    leakage_spearman: float = 0.97
    duplicate_critical_frac: float = 0.02
    near_constant_frac: float = 0.99
    high_missing_frac: float = 0.40
    high_cardinality_min: int = 50
    imbalance_warn: float = 0.01
    imbalance_critical: float = 0.001
    informative_missing_p: float = 1e-6
    informative_missing_min_frac: float = 0.02


@dataclass
class CheckContext:
    """Everything a check needs to do its job."""

    df: pd.DataFrame
    target: str | None
    task_type: str | None
    thresholds: Thresholds

    @property
    def n_rows(self) -> int:
        return len(self.df)

    @property
    def feature_cols(self) -> list[str]:
        return [c for c in self.df.columns if c != self.target]

    @property
    def y(self) -> pd.Series | None:
        return self.df[self.target] if self.target else None


CheckFn = Callable[[CheckContext], list[Finding]]
CHECKS: list[CheckFn] = []


def register(fn: CheckFn) -> CheckFn:
    CHECKS.append(fn)
    return fn


# ---------------------------------------------------------------------------
# Structural checks (no target required)
# ---------------------------------------------------------------------------
@register
def check_duplicate_rows(ctx: CheckContext) -> list[Finding]:
    n_dupe = int(ctx.df.duplicated().sum())
    if n_dupe == 0:
        return []
    frac = n_dupe / ctx.n_rows
    sev = "critical" if frac > ctx.thresholds.duplicate_critical_frac else "warn"
    return [
        Finding(
            check="duplicate_rows",
            severity=sev,
            title=f"{n_dupe:,} duplicate rows ({frac:.1%})",
            detail=(
                "Exact-duplicate rows leak across train/test splits and inflate "
                "cross-validation scores, because the same record can appear on "
                "both sides of a fold."
            ),
            evidence={"n_duplicates": n_dupe, "fraction": round(frac, 4)},
            fix=(
                "Drop exact duplicates with df.drop_duplicates(), or de-duplicate "
                "on a business key, before splitting."
            ),
        )
    ]


@register
def check_near_constant(ctx: CheckContext) -> list[Finding]:
    hits: list[tuple[str, str]] = []
    for c in ctx.feature_cols:
        col = ctx.df[c]
        if col.nunique(dropna=True) <= 1:
            hits.append((c, "constant"))
            continue
        if not col.notna().any():
            continue
        top_frac = col.value_counts(normalize=True, dropna=False).iloc[0]
        if top_frac >= ctx.thresholds.near_constant_frac:
            hits.append((c, f"{top_frac:.1%} single value"))
    if not hits:
        return []
    return [
        Finding(
            check="near_constant",
            severity="warn",
            title=f"{len(hits)} constant / near-constant feature(s)",
            detail=(
                "These columns carry almost no signal and can destabilise some "
                "models (zero variance breaks standardisation, for example)."
            ),
            columns=[c for c, _ in hits],
            evidence=dict(hits),
            fix="Drop them, or confirm they are intentional constants.",
        )
    ]


@register
def check_id_columns(ctx: CheckContext) -> list[Finding]:
    hits = [c for c in ctx.feature_cols if is_id_like(ctx.df[c], ctx.n_rows)]
    if not hits:
        return []
    return [
        Finding(
            check="id_columns",
            severity="warn",
            title=f"{len(hits)} ID-like column(s)",
            detail=(
                "Near-unique or monotonic columns behave like row identifiers. "
                "Tree models can memorise them, and if rows are time-ordered a "
                "monotonic id secretly encodes the future."
            ),
            columns=hits,
            fix="Exclude from features, or hash/bucket if the id itself is meaningful.",
        )
    ]


@register
def check_high_cardinality(ctx: CheckContext) -> list[Finding]:
    hits: list[tuple[str, int]] = []
    for c in ctx.feature_cols:
        col = ctx.df[c]
        if not is_categorical_like(col):
            continue
        card = col.nunique(dropna=True)
        if ctx.thresholds.high_cardinality_min <= card < 0.98 * ctx.n_rows:
            hits.append((c, int(card)))
    if not hits:
        return []
    return [
        Finding(
            check="high_cardinality",
            severity="info",
            title=f"{len(hits)} high-cardinality categorical(s)",
            detail=(
                "One-hot encoding will explode dimensionality, and rare categories "
                "are a common overfitting route."
            ),
            columns=[c for c, _ in hits],
            evidence=dict(hits),
            fix="Use target/frequency encoding, hashing, or group rare levels.",
        )
    ]


@register
def check_high_missingness(ctx: CheckContext) -> list[Finding]:
    if not ctx.feature_cols:
        return []
    miss = ctx.df[ctx.feature_cols].isna().mean().sort_values(ascending=False)
    heavy = miss[miss > ctx.thresholds.high_missing_frac]
    if not len(heavy):
        return []
    return [
        Finding(
            check="high_missingness",
            severity="warn",
            title=f"{len(heavy)} feature(s) over "
            f"{ctx.thresholds.high_missing_frac:.0%} missing",
            detail="Heavily-missing features add little and can bias imputation.",
            columns=list(heavy.index),
            evidence={c: round(float(v), 3) for c, v in heavy.items()},
            fix="Drop, or model missingness explicitly with an indicator.",
        )
    ]


# ---------------------------------------------------------------------------
# Target-dependent checks
# ---------------------------------------------------------------------------
@register
def check_missing_target(ctx: CheckContext) -> list[Finding]:
    if ctx.target is None:
        return []
    n_missing = int(ctx.y.isna().sum())
    if n_missing == 0:
        return []
    return [
        Finding(
            check="missing_target",
            severity="warn",
            title=f"{n_missing:,} rows have a missing target",
            detail="These rows cannot be used for supervised training.",
            evidence={"n_missing": n_missing},
            fix="Drop them, or route them to a semi-supervised pipeline.",
        )
    ]


@register
def check_class_imbalance(ctx: CheckContext) -> list[Finding]:
    if ctx.target is None or ctx.task_type not in ("binary", "multiclass"):
        return []
    vc = ctx.y.value_counts(normalize=True, dropna=True)
    if vc.empty:
        return []
    minority = float(vc.min())
    if minority >= ctx.thresholds.imbalance_warn:
        return []
    sev = "critical" if minority < ctx.thresholds.imbalance_critical else "warn"
    return [
        Finding(
            check="class_imbalance",
            severity=sev,
            title=f"Severe class imbalance (minority = {minority:.2%})",
            detail=(
                "Accuracy is meaningless at this ratio, and naive splits may leave "
                "folds with zero minority examples."
            ),
            evidence={str(k): round(float(v), 5) for k, v in vc.items()},
            fix=(
                "Use stratified splits, class weights or resampling, and evaluate "
                "with PR-AUC / recall rather than accuracy."
            ),
        )
    ]


@register
def check_target_leakage(ctx: CheckContext) -> list[Finding]:
    """Flagship check: features that predict the target almost perfectly alone."""
    if ctx.target is None:
        return []

    th = ctx.thresholds
    y = ctx.y
    suspects: list[tuple[str, str, float]] = []

    if ctx.task_type == "binary":
        classes = y.dropna().unique()
        if len(classes) < 2:
            return []
        positive = classes[-1]
        y_bin = (y == positive).to_numpy().astype(int)
        for c in ctx.feature_cols:
            col = ctx.df[c]
            score: float | None = None
            metric = ""
            threshold = 1.1
            if pd.api.types.is_numeric_dtype(col):
                score = auc_numeric_vs_binary(col, y_bin)
                metric, threshold = "AUC", th.leakage_auc
            elif purity_is_trustworthy(col, ctx.n_rows):
                score = purity_categorical_vs_target(col, y)
                metric, threshold = "purity", th.leakage_purity
            if score is not None and score >= threshold:
                suspects.append((c, metric, round(float(score), 4)))

    elif ctx.task_type == "multiclass":
        for c in ctx.feature_cols:
            col = ctx.df[c]
            if not purity_is_trustworthy(col, ctx.n_rows):
                continue
            score = purity_categorical_vs_target(col.astype("object"), y)
            if score >= th.leakage_purity:
                suspects.append((c, "purity", round(float(score), 4)))

    elif ctx.task_type == "regression":
        for c in ctx.feature_cols:
            col = ctx.df[c]
            if not pd.api.types.is_numeric_dtype(col):
                continue
            rho = spearman_abs(col, y)
            if rho is not None and rho >= th.leakage_spearman:
                suspects.append((c, "|spearman|", round(float(rho), 4)))

    if not suspects:
        return []

    return [
        Finding(
            check="target_leakage",
            severity="critical",
            title=f"{len(suspects)} likely target-leakage feature(s)",
            detail=(
                "Each of these predicts the target almost perfectly on its own. "
                "That usually means the feature is a proxy, a post-outcome value, "
                "or a copy of the label — information you would NOT have at "
                "prediction time. Left in, it produces spectacular offline metrics "
                "that vanish in production."
            ),
            columns=[c for c, _, _ in suspects],
            evidence={c: f"{m}={s}" for c, m, s in suspects},
            fix=(
                "For each column ask: 'is this knowable at the moment I predict?' "
                "If not (or if it is derived from the outcome), remove it. If it is "
                "legitimately that predictive, keep it but verify the timing."
            ),
        )
    ]


@register
def check_informative_missingness(ctx: CheckContext) -> list[Finding]:
    """Missingness that is itself strongly associated with the label."""
    if ctx.target is None or ctx.task_type not in ("binary", "multiclass"):
        return []

    th = ctx.thresholds
    y_code = ctx.y.astype("category").cat.codes
    hits: list[tuple[str, float]] = []

    for c in ctx.feature_cols:
        miss_ind = ctx.df[c].isna().astype(int)
        frac = miss_ind.mean()
        if not (0 < frac < 1) or frac <= th.informative_missing_min_frac:
            continue
        try:
            table = pd.crosstab(miss_ind, y_code)
            if table.shape[0] < 2 or table.shape[1] < 2:
                continue
            _, p, _, _ = scipy_stats.chi2_contingency(table)
        except ValueError:
            continue
        if p < th.informative_missing_p:
            hits.append((c, float(p)))

    if not hits:
        return []

    return [
        Finding(
            check="informative_missingness",
            severity="warn",
            title=f"{len(hits)} feature(s) with target-linked missingness",
            detail=(
                "Whether the value is missing is itself strongly associated with the "
                "label. This can be genuine signal, but it is often a leak — for "
                "example a field only populated after the outcome is known."
            ),
            columns=[c for c, _ in hits],
            evidence={c: f"chi2 p={p:.3g}" for c, p in hits},
            fix=(
                "Check the data-generating process for each. Add an explicit "
                "missingness indicator only if it is available at prediction time."
            ),
        )
    ]

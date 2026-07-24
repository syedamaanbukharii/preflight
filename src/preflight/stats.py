"""Pure statistical helpers used by the checks.

No model fitting, no randomness — every function here is a deterministic
statistic over the data, which keeps audits reproducible.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def infer_task(y: pd.Series) -> str:
    """Infer the supervised task type from the target column."""
    y = y.dropna()
    n_unique = y.nunique()
    if pd.api.types.is_numeric_dtype(y) and n_unique > 20:
        return "regression"
    if n_unique == 2:
        return "binary"
    return "multiclass"


def auc_numeric_vs_binary(x: pd.Series, y_bin: np.ndarray) -> float | None:
    """Rank-based AUC of a single numeric feature against a binary target.

    Uses the Mann-Whitney U statistic (equivalent to AUC), so it needs no model
    fitting and is direction-agnostic (folded to >= 0.5).
    """
    mask = x.notna()
    xv = x[mask].to_numpy()
    yv = y_bin[mask.to_numpy()]
    n_pos = int(yv.sum())
    n_neg = int(len(yv) - n_pos)
    if n_pos == 0 or n_neg == 0 or len(xv) < 10:
        return None
    try:
        u, _ = stats.mannwhitneyu(xv[yv == 1], xv[yv == 0], alternative="two-sided")
    except ValueError:
        return None
    auc = u / (n_pos * n_neg)
    return max(auc, 1.0 - auc)


def purity_categorical_vs_target(x: pd.Series, y: pd.Series) -> float:
    """Best accuracy achievable by predicting the majority target class within
    each category of ``x``. 1.0 means the category perfectly determines the label.
    """
    d = pd.DataFrame({"x": x.astype("object"), "y": y}).dropna()
    if len(d) == 0:
        return 0.0
    # sum of the majority-class count within each category (one value per group)
    correct = d.groupby("x")["y"].agg(lambda s: s.value_counts().iloc[0]).sum()
    return correct / len(d)


def spearman_abs(x: pd.Series, y: pd.Series) -> float | None:
    """Absolute Spearman rank correlation between a numeric feature and target."""
    mask = x.notna() & y.notna()
    if mask.sum() < 10:
        return None
    xv, yv = x[mask], y[mask]
    if xv.nunique() < 2 or yv.nunique() < 2:
        return None
    rho, _ = stats.spearmanr(xv, yv)
    return abs(rho) if not math.isnan(rho) else None


def purity_is_trustworthy(x: pd.Series, n_rows: int) -> bool:
    """Category purity only means something when categories have enough rows.

    With many tiny categories (high cardinality) every group is trivially
    "pure", which would falsely look like leakage. Require an average group
    size of at least 5 and cardinality below half the rows.
    """
    card = x.nunique(dropna=True)
    n_valid = int(x.notna().sum())
    if card < 2 or n_valid == 0:
        return False
    return (n_valid / card) >= 5 and card <= 0.5 * n_rows


def is_categorical_like(x: pd.Series) -> bool:
    """True for object / string / categorical / boolean columns.

    pandas 3.x introduced a dedicated ``str`` dtype, so a bare ``dtype == object``
    comparison silently misses string columns. This helper works across
    pandas 1.x, 2.x and 3.x.
    """
    dtype = x.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return True
    if pd.api.types.is_bool_dtype(dtype):
        return True
    if pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_datetime64_any_dtype(dtype):
        return False
    return dtype is object or pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype)


def is_id_like(x: pd.Series, n_rows: int) -> bool:
    """True if a column behaves like a row identifier rather than a feature."""
    if n_rows <= 20:
        return False
    is_intish = pd.api.types.is_integer_dtype(x)
    is_strish = is_categorical_like(x)
    # continuous floats are legitimately near-unique; only ints/strings are IDs
    if x.nunique(dropna=True) >= 0.95 * n_rows and (is_intish or is_strish):
        return True
    # monotonic integer sequence (row index masquerading as a feature)
    return bool(is_intish and x.is_monotonic_increasing and x.nunique() == n_rows)

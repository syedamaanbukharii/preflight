"""The audit orchestrator: runs every registered check and assembles a Report."""
from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from .checks import CHECKS, CheckContext, Thresholds
from .models import Finding, Report
from .stats import infer_task


def audit(
    df: pd.DataFrame,
    target: str | None = None,
    dataset_name: str = "dataset",
    thresholds: Thresholds | None = None,
    exclude: Sequence[str] | None = None,
) -> Report:
    """Run the full pre-modeling audit.

    Parameters
    ----------
    df:
        The dataset to audit.
    target:
        Name of the label column. Target-dependent checks (leakage, imbalance,
        informative missingness) are skipped when this is ``None``.
    dataset_name:
        Label used in report headers.
    thresholds:
        Optional :class:`~preflight.checks.Thresholds` override.
    exclude:
        Columns to ignore entirely (known IDs, free-text blobs, and so on).

    Returns
    -------
    Report
        Findings plus a GO / REVIEW / STOP verdict.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"df must be a pandas DataFrame, got {type(df).__name__}")
    if df.empty:
        raise ValueError("cannot audit an empty DataFrame")

    if exclude:
        keep = [c for c in df.columns if c not in set(exclude)]
        df = df[keep]

    if target is not None and target not in df.columns:
        raise KeyError(
            f"target column {target!r} not found. Available: {list(df.columns)[:20]}"
        )

    task_type = infer_task(df[target]) if target is not None else None
    ctx = CheckContext(
        df=df,
        target=target,
        task_type=task_type,
        thresholds=thresholds or Thresholds(),
    )

    findings: list[Finding] = []
    for check in CHECKS:
        findings.extend(check(ctx))

    if not any(f.severity in ("warn", "critical") for f in findings):
        findings.append(
            Finding(
                check="all_clear",
                severity="ok",
                title="No blocking issues detected",
                detail="The dataset passed all pre-modeling checks.",
            )
        )

    return Report(
        dataset_name=dataset_name,
        n_rows=len(df),
        n_cols=df.shape[1],
        target=target,
        task_type=task_type,
        findings=findings,
    )


def audit_csv(path: str, target: str | None = None, **kwargs) -> Report:
    """Convenience wrapper: read a CSV and audit it."""
    df = pd.read_csv(path)
    name = kwargs.pop("dataset_name", path.split("/")[-1])
    return audit(df, target=target, dataset_name=name, **kwargs)

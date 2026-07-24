"""PreFlight — a pre-modeling data audit for tabular ML.

Catch target leakage, duplicate rows and other silent metric-inflators *before*
you build a model, not after it fails in production.

    >>> from preflight import audit
    >>> report = audit(df, target="churned")
    >>> report.verdict
    'STOP'
    >>> report.to_html("report.html")
"""
from __future__ import annotations

__version__ = "1.0.0"

from .checks import CHECKS, CheckContext, Thresholds
from .core import audit, audit_csv
from .models import Finding, Report
from .severity import SEV_LABEL, SEV_ORDER

__all__ = [
    "__version__",
    "audit",
    "audit_csv",
    "Report",
    "Finding",
    "Thresholds",
    "CheckContext",
    "CHECKS",
    "SEV_ORDER",
    "SEV_LABEL",
]

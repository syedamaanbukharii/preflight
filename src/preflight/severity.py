"""Severity levels used across PreFlight findings."""
from __future__ import annotations

SEV_ORDER = {"ok": 0, "info": 1, "warn": 2, "critical": 3}
SEV_LABEL = {"ok": "OK", "info": "INFO", "warn": "WARN", "critical": "CRITICAL"}

VERDICT_FROM_RANK = {3: "STOP", 2: "REVIEW", 1: "GO", 0: "GO"}

VERDICT_REASON = {
    "STOP": (
        "Critical issues found. Modeling on this data will likely produce "
        "misleading results. Fix the criticals first."
    ),
    "REVIEW": (
        "No blockers, but issues need a human decision before you trust "
        "downstream metrics."
    ),
    "GO": "No significant issues detected. Cleared for modeling.",
}

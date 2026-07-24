"""Plain-text terminal rendering of a Report."""
from __future__ import annotations

from .models import Report

_BAR = "=" * 72
_MARK = {"STOP": "[X] STOP", "REVIEW": "[!] REVIEW", "GO": "[+] GO"}


def render_text(rep: Report) -> str:
    counts = rep.counts()
    lines: list[str] = [
        _BAR,
        f"  PREFLIGHT AUDIT  -  {rep.dataset_name}",
        _BAR,
        f"  rows: {rep.n_rows:,}   cols: {rep.n_cols}   "
        f"target: {rep.target or '(none)'}   task: {rep.task_type or 'n/a'}",
        f"  findings: {counts['critical']} critical, {counts['warn']} warn, "
        f"{counts['info']} info",
        "",
        f"  VERDICT: {_MARK[rep.verdict]}",
        f"  {rep.verdict_reason}",
        _BAR,
        "",
    ]

    for f in rep.sorted_findings():
        if f.severity == "ok":
            continue
        cols = ""
        if f.columns:
            shown = ", ".join(f.columns[:6])
            more = "..." if len(f.columns) > 6 else ""
            cols = f"  ({shown}{more})"
        lines.append(f"[{f.sev_label}]".ljust(11) + f" {f.title}{cols}")
        lines.append(f"            {f.detail}")
        if f.evidence:
            preview = ", ".join(
                f"{k}={v}" for k, v in list(f.evidence.items())[:5]
            )
            lines.append(f"            evidence: {preview}")
        if f.fix:
            lines.append(f"            -> fix: {f.fix}")
        lines.append("")

    if rep.verdict == "GO":
        lines.append("  No blocking issues detected. Cleared for modeling.")
        lines.append("")

    if rep.ai_summary:
        lines.append(_BAR)
        lines.append("  AI SUMMARY")
        lines.append(_BAR)
        lines.append(rep.ai_summary)
        lines.append("")

    return "\n".join(lines)

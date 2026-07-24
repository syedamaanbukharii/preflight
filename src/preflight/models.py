"""Core data models: Finding and Report."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from .severity import SEV_LABEL, SEV_ORDER, VERDICT_FROM_RANK, VERDICT_REASON


@dataclass
class Finding:
    """A single issue (or clean result) discovered by a check."""

    check: str
    severity: str
    title: str
    detail: str
    columns: list[str] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)
    fix: str = ""

    def __post_init__(self) -> None:
        if self.severity not in SEV_ORDER:
            raise ValueError(
                f"unknown severity {self.severity!r}; "
                f"expected one of {sorted(SEV_ORDER)}"
            )

    @property
    def sev_rank(self) -> int:
        return SEV_ORDER[self.severity]

    @property
    def sev_label(self) -> str:
        return SEV_LABEL[self.severity]


@dataclass
class Report:
    """The full audit result for one dataset."""

    dataset_name: str
    n_rows: int
    n_cols: int
    target: str | None = None
    task_type: str | None = None
    findings: list[Finding] = field(default_factory=list)
    created: str = field(
        default_factory=lambda: datetime.now().isoformat(timespec="seconds")
    )
    ai_summary: str | None = None

    # ---- verdict ----------------------------------------------------------
    @property
    def verdict(self) -> str:
        worst = max((f.sev_rank for f in self.findings), default=0)
        return VERDICT_FROM_RANK[worst]

    @property
    def verdict_reason(self) -> str:
        return VERDICT_REASON[self.verdict]

    @property
    def exit_code(self) -> int:
        """0 for GO/REVIEW, 2 for STOP — lets the CLI gate a CI pipeline."""
        return 2 if self.verdict == "STOP" else 0

    # ---- accessors --------------------------------------------------------
    def counts(self) -> dict[str, int]:
        c = dict.fromkeys(SEV_ORDER, 0)
        for f in self.findings:
            c[f.severity] += 1
        return c

    def sorted_findings(self) -> list[Finding]:
        return sorted(self.findings, key=lambda f: (-f.sev_rank, f.check))

    def blocking(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "critical"]

    def get(self, check: str) -> Finding | None:
        """Return the finding for a given check id, if present."""
        for f in self.findings:
            if f.check == check:
                return f
        return None

    def flagged_columns(self, check: str) -> set[str]:
        f = self.get(check)
        return set(f.columns) if f else set()

    # ---- serialisation ----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["verdict"] = self.verdict
        d["verdict_reason"] = self.verdict_reason
        d["counts"] = self.counts()
        return d

    def to_json(self, path: str | None = None, indent: int = 2) -> str:
        payload = json.dumps(self.to_dict(), indent=indent, default=str)
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(payload)
        return payload

    def to_html(self, path: str | None = None) -> str:
        from .report_html import render_html

        markup = render_html(self)
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(markup)
        return markup

    def to_terminal(self, echo: bool = True) -> str:
        from .report_text import render_text

        text = render_text(self)
        if echo:
            print(text)
        return text

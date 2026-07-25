"""OPTIONAL AI layer.

PreFlight's detection is entirely statistical and deterministic — no LLM is
involved in deciding whether something is a leak. This module does one narrowly
scoped job: turn the structured findings into a short, plain-English
remediation note for a stakeholder who does not read AUC tables.

Design notes
------------
* Disabled unless ``ANTHROPIC_API_KEY`` is set and ``--ai`` is passed.
* **Privacy:** only column *names*, check ids and aggregate statistics are sent.
  No cell values, no rows, no samples of your data ever leave the process.
* Failures are non-fatal: if the API is unreachable the audit still succeeds.
* Deterministic-ish: temperature is pinned low so summaries stay stable.

Why there is no RAG / vector DB / agent here: there is no corpus to retrieve
from and no multi-step decision to delegate. The knowledge is the statistics we
just computed. Adding embeddings would add cost and latency for no signal.
"""
from __future__ import annotations

import json
import os

from .models import Report

DEFAULT_MODEL = "claude-3-5-sonnet-latest"
_SYSTEM_PROMPT = (
    "You are a senior data scientist reviewing an automated pre-modeling data "
    "audit. You will receive JSON containing check results: column names, "
    "severities and summary statistics. Write a concise briefing of at most 150 "
    "words for the team that owns this dataset.\n\n"
    "Rules:\n"
    "- Lead with the single most important action.\n"
    "- Name the specific columns involved.\n"
    "- Explain the business consequence of ignoring the criticals.\n"
    "- Do not invent findings that are not in the JSON.\n"
    "- If a leak is flagged, say plainly that offline metrics cannot be trusted "
    "until it is resolved.\n"
    "- Plain prose, no markdown headers, no bullet lists."
)


class AIUnavailable(RuntimeError):
    """Raised when the AI layer is requested but cannot be used."""


def _payload(rep: Report) -> str:
    """Build the minimal, privacy-safe payload describing the audit."""
    return json.dumps(
        {
            "dataset": rep.dataset_name,
            "n_rows": rep.n_rows,
            "n_cols": rep.n_cols,
            "target": rep.target,
            "task_type": rep.task_type,
            "verdict": rep.verdict,
            "findings": [
                {
                    "check": f.check,
                    "severity": f.severity,
                    "title": f.title,
                    "columns": f.columns,
                    "evidence": {k: str(v) for k, v in f.evidence.items()},
                }
                for f in rep.sorted_findings()
                if f.severity != "ok"
            ],
        },
        default=str,
    )


def is_available() -> bool:
    """True if both the SDK and an API key are present."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return False
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return True


def summarize(
    rep: Report,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 500,
    timeout: float = 30.0,
) -> str:
    """Generate a plain-English summary of the audit.

    Raises :class:`AIUnavailable` if the SDK or API key is missing.
    """
    try:
        import anthropic
    except ImportError as exc:
        raise AIUnavailable(
            "The 'anthropic' package is not installed. "
            "Install the optional extra: pip install 'preflight-ml[ai]'"
        ) from exc

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise AIUnavailable(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add "
            "your key, or export it in your shell."
        )

    client = anthropic.Anthropic(timeout=timeout)
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        temperature=0.2,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": _payload(rep)}],
    )
    return "".join(
        block.text for block in response.content if getattr(block, "type", "") == "text"
    ).strip()


def attach_summary(rep: Report, model: str = DEFAULT_MODEL) -> str | None:
    """Attach an AI summary to the report, swallowing any failure.

    Returns the summary, or ``None`` if it could not be produced. The audit
    itself is never blocked by an AI failure.
    """
    try:
        rep.ai_summary = summarize(rep, model=model)
        return rep.ai_summary
    except Exception as exc:  # noqa: BLE001 - AI is strictly best-effort
        rep.ai_summary = None
        import warnings

        warnings.warn(f"AI summary unavailable: {exc}", RuntimeWarning, stacklevel=2)
        return None

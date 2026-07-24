"""Standalone HTML rendering of a Report (no external assets, no CDN)."""
from __future__ import annotations

import html as _html

from .models import Report

VERDICT_COLOR = {"STOP": "#c0392b", "REVIEW": "#b9770e", "GO": "#1e8449"}
SEV_COLOR = {
    "critical": "#c0392b",
    "warn": "#b9770e",
    "info": "#2471a3",
    "ok": "#1e8449",
}


def _esc(value: object) -> str:
    return _html.escape(str(value))


def _render_cards(rep: Report) -> str:
    cards: list[str] = []
    for f in rep.sorted_findings():
        if f.severity == "ok" and rep.verdict != "GO":
            continue
        color = SEV_COLOR[f.severity]

        chips = "".join(
            f'<span class="chip">{_esc(c)}</span>' for c in f.columns[:15]
        )
        chips_html = f'<div class="chips">{chips}</div>' if chips else ""

        evidence_html = ""
        if f.evidence:
            rows = "".join(
                f"<tr><td>{_esc(k)}</td><td>{_esc(v)}</td></tr>"
                for k, v in list(f.evidence.items())[:25]
            )
            evidence_html = f'<table class="ev">{rows}</table>'

        fix_html = (
            f'<div class="fix"><b>Fix &middot;</b> {_esc(f.fix)}</div>' if f.fix else ""
        )

        cards.append(
            f"""
    <div class="card" style="border-left-color:{color}">
      <div class="card-head">
        <span class="sev" style="background:{color}">{f.sev_label}</span>
        <span class="ctitle">{_esc(f.title)}</span>
      </div>
      <p class="detail">{_esc(f.detail)}</p>
      {chips_html}
      {evidence_html}
      {fix_html}
    </div>"""
        )
    return "".join(cards)


def render_html(rep: Report) -> str:
    counts = rep.counts()
    verdict_color = VERDICT_COLOR[rep.verdict]
    cards = _render_cards(rep)

    ai_block = ""
    if rep.ai_summary:
        ai_block = f"""
  <div class="ai">
    <div class="ai-head">AI summary</div>
    <p>{_esc(rep.ai_summary)}</p>
  </div>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PreFlight audit &mdash; {_esc(rep.dataset_name)}</title>
<style>
  :root {{ --ink:#1a1a1a; --muted:#6b7280; --line:#e5e7eb; --bg:#f7f8fa; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink);
    font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }}
  .wrap {{ max-width:880px; margin:0 auto; padding:32px 20px 64px; }}
  header {{ display:flex; align-items:baseline; gap:12px; flex-wrap:wrap; }}
  h1 {{ font-size:22px; margin:0; letter-spacing:-.3px; }}
  .sub {{ color:var(--muted); font-size:13px; }}
  .meta {{ display:flex; flex-wrap:wrap; gap:18px; margin:16px 0 6px;
    font-size:13px; color:var(--muted); }}
  .meta b {{ color:var(--ink); }}
  .verdict {{ margin:22px 0 8px; padding:20px 24px; border-radius:14px;
    background:#fff; border:1px solid var(--line);
    box-shadow:0 1px 3px rgba(0,0,0,.04); }}
  .verdict .big {{ font-size:30px; font-weight:700; color:{verdict_color};
    letter-spacing:-.5px; }}
  .verdict .why {{ color:var(--muted); margin-top:4px; }}
  .counts {{ display:flex; gap:10px; margin:14px 0 26px; flex-wrap:wrap; }}
  .pill {{ padding:6px 12px; border-radius:999px; font-size:13px; font-weight:600;
    background:#fff; border:1px solid var(--line); }}
  .card {{ background:#fff; border:1px solid var(--line); border-left-width:5px;
    border-radius:12px; padding:16px 18px; margin:12px 0;
    box-shadow:0 1px 2px rgba(0,0,0,.03); }}
  .card-head {{ display:flex; align-items:center; gap:10px; margin-bottom:6px;
    flex-wrap:wrap; }}
  .sev {{ color:#fff; font-size:11px; font-weight:700; letter-spacing:.4px;
    padding:3px 8px; border-radius:6px; }}
  .ctitle {{ font-weight:650; font-size:15.5px; }}
  .detail {{ margin:6px 0 10px; color:#374151; }}
  .chips {{ margin:8px 0; }}
  .chip {{ display:inline-block; font-family:ui-monospace,Menlo,monospace;
    font-size:12px; background:#f1f3f5; border:1px solid var(--line);
    border-radius:6px; padding:2px 7px; margin:2px 4px 2px 0; }}
  table.ev {{ border-collapse:collapse; margin:8px 0; font-size:12.5px; }}
  table.ev td {{ border:1px solid var(--line); padding:3px 9px;
    font-family:ui-monospace,Menlo,monospace; }}
  table.ev td:first-child {{ color:var(--muted); }}
  .fix {{ margin-top:10px; font-size:13.5px; background:#f0f6ff;
    border:1px solid #d6e6ff; border-radius:8px; padding:9px 12px; }}
  .ai {{ margin-top:22px; background:#fff; border:1px solid var(--line);
    border-radius:12px; padding:16px 18px; }}
  .ai-head {{ font-weight:650; margin-bottom:6px; }}
  footer {{ margin-top:36px; color:var(--muted); font-size:12px;
    border-top:1px solid var(--line); padding-top:14px; }}
</style>
</head>
<body><div class="wrap">
  <header>
    <h1>PreFlight audit</h1>
    <span class="sub">{_esc(rep.dataset_name)}</span>
  </header>
  <div class="meta">
    <span><b>{rep.n_rows:,}</b> rows</span>
    <span><b>{rep.n_cols}</b> columns</span>
    <span>target <b>{_esc(rep.target) if rep.target else '&mdash;'}</b></span>
    <span>task <b>{_esc(rep.task_type) if rep.task_type else '&mdash;'}</b></span>
  </div>
  <div class="verdict">
    <div class="big">{rep.verdict}</div>
    <div class="why">{_esc(rep.verdict_reason)}</div>
  </div>
  <div class="counts">
    <span class="pill" style="color:{SEV_COLOR['critical']}">{counts['critical']} critical</span>
    <span class="pill" style="color:{SEV_COLOR['warn']}">{counts['warn']} warn</span>
    <span class="pill" style="color:{SEV_COLOR['info']}">{counts['info']} info</span>
  </div>
  {cards}
  {ai_block}
  <footer>Generated by PreFlight &middot; {_esc(rep.created)} &middot;
    run before you model, not after.</footer>
</div></body>
</html>"""

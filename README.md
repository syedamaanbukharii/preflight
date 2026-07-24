# PreFlight

**A pre-modeling data audit for tabular ML.** Catch target leakage, duplicate rows and other silent metric-inflators *before* you build a model — not after it fails in production.

[![CI](https://github.com/YOUR_USERNAME/preflight/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/preflight/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## The problem

The most expensive bug in applied ML is **target leakage**: a feature that carries information about the label which you would not actually have at prediction time — a post-outcome field, a proxy, or a copy of the target.

The model posts a beautiful cross-validation score. It ships. It collapses.

Its cousins do the same damage more quietly: duplicate rows leaking across CV folds, ID columns memorised by tree models, informative missingness, near-constant features.

Existing profilers (`ydata-profiling`, `pandas-profiling`) give you *statistics*. They do not give you a **go / no-go decision**, and they do not hunt for leakage. PreFlight does exactly that.

### Measured impact

On the bundled demo dataset, which has two leaks planted in it:

```
CV AUC WITH leaky features (what you'd proudly report): 1.000
CV AUC WITHOUT leaks (honest, production-realistic):    0.634
```

That **0.366 illusory gain** is what a 30-second preflight check saves you from shipping.

---

## Install

```bash
pip install preflight-ml                  # core (pandas, numpy, scipy only)
pip install 'preflight-ml[ai]'            # + optional LLM summaries
pip install 'preflight-ml[api]'           # + optional FastAPI service
pip install 'preflight-ml[all]'           # everything
```

From source:

```bash
git clone https://github.com/YOUR_USERNAME/preflight.git
cd preflight
pip install -e ".[dev]"
pytest
```

---

## Quickstart

**CLI** — exits with code `2` on STOP, so it can gate a pipeline:

```bash
preflight data.csv --target churned --html report.html --json report.json
```

**Python:**

```python
from preflight import audit

report = audit(df, target="churned")

print(report.verdict)                    # 'STOP' | 'REVIEW' | 'GO'
print(report.flagged_columns("target_leakage"))
report.to_terminal()
report.to_html("report.html")
```

**Gate a training script:**

```python
report = audit(df, target="churned")
if report.verdict == "STOP":
    raise RuntimeError(f"Data not fit for modeling: {report.blocking()}")
```

**In CI:**

```yaml
- name: Data quality gate
  run: preflight data/train.csv --target label --fail-on critical
```

---

## What it checks

| Check | Severity | Catches |
|---|---|---|
| **Target leakage** (flagship) | CRITICAL | Features that predict the label almost perfectly alone |
| Duplicate rows | CRITICAL / WARN | Records leaking across train/test folds |
| Class imbalance | CRITICAL / WARN | Ratios where accuracy is meaningless |
| Informative missingness | WARN | "Is missing" is itself linked to the label |
| Near-constant features | WARN | Zero-signal columns that destabilise models |
| ID-like columns | WARN | Row identifiers memorised as features |
| High missingness | WARN | Columns too sparse to trust |
| Missing target rows | WARN | Rows unusable for supervised training |
| High-cardinality categoricals | INFO | One-hot blowups, rare-category overfitting |

The task type (binary / multiclass / regression) is inferred automatically, and the right leakage statistic is chosen for each column type:

| Feature | Target | Statistic |
|---|---|---|
| numeric | binary | Mann-Whitney U → AUC |
| categorical | binary / multiclass | category purity |
| numeric | regression | absolute Spearman ρ |

### Why it does not false-positive

Two guards, both covered by regression tests:

- **High-cardinality guard.** With many tiny categories every group is trivially "pure", which naively looks like a perfect predictor. Purity is only computed when the average group has ≥ 5 rows.
- **Float/ID guard.** Continuous features are legitimately near-unique, so only integer and string columns are eligible to be flagged as IDs.

---

## Architecture, and the AI-stack question

A fair question when you see a data-science repo in 2026: *where are the LLM, the vector database, the embeddings, the agents?*

**Deliberately absent from the core — and that is the correct engineering decision.**

Leakage detection is a *statistical* problem with exact answers. Mann-Whitney U, category purity, Spearman ρ and chi-square give provably correct, deterministic, instant results. An LLM would make the same decision slower, more expensively, and non-reproducibly. Two runs on the same data must give the same verdict; that is non-negotiable for something gating a pipeline.

| Component | Used? | Reasoning |
|---|---|---|
| **LLM** | Optional, explanation only | Detection is statistical. The LLM only *narrates* findings for non-technical stakeholders. Never decides. |
| **Embedding model** | No | Nothing here is a semantic-similarity problem. Column relationships are measured numerically. |
| **Vector database** | No | No corpus to retrieve from. A vector DB would add infrastructure for zero signal. |
| **RAG / retrieval** | No | The "knowledge" is the statistics computed on your dataframe seconds ago. There is nothing to retrieve. |
| **AI agents** | No | The flow is a fixed, ordered pipeline of checks. Agentic planning adds nondeterminism to a task that has one correct sequence. |
| **Framework** | stdlib + pandas/numpy/scipy | Core has no web framework. FastAPI is an optional extra for serving. |

### Where the LLM *does* earn its place

One narrow job: turning structured findings into a plain-English briefing.

```bash
export ANTHROPIC_API_KEY=...   # or use a .env file
preflight data.csv --target churned --ai
```

Implemented in [`src/preflight/ai.py`](src/preflight/ai.py). Three properties matter:

1. **Privacy.** Only column *names*, check ids and aggregate statistics are transmitted. No cell values, no rows, no samples. Enforced by a test (`TestAIPrivacy`) that asserts actual data values never appear in the payload.
2. **Optional.** Core has zero AI dependencies. Absent key → audit runs normally.
3. **Non-fatal.** An API failure emits a warning; the audit result is unaffected.

### If you *did* want to add retrieval later

The honest use case would be a **remediation knowledge base**: retrieve your org's past leakage incidents and internal data-contract docs to give context-specific advice ("`refund_amount` was flagged in the 2024 billing model too"). That would justify embeddings and a vector store. It is out of scope here — noted in the roadmap rather than bolted on for résumé value.

---

## Project layout

```
preflight/
├── src/preflight/
│   ├── __init__.py        public API
│   ├── core.py            audit orchestrator
│   ├── checks.py          each check, independently registered
│   ├── stats.py           pure statistical helpers
│   ├── models.py          Finding / Report dataclasses
│   ├── severity.py        severity + verdict constants
│   ├── report_text.py     terminal renderer
│   ├── report_html.py     standalone HTML renderer
│   ├── ai.py              OPTIONAL LLM summary layer
│   ├── api.py             OPTIONAL FastAPI service
│   └── cli.py             command-line interface
├── tests/                 43 tests
├── examples/
├── .github/workflows/ci.yml
├── .env.example           template (committed)
├── .gitignore             blocks .env and every secret pattern
└── pyproject.toml
```

### Adding your own check

Checks are self-registering. Write a function, decorate it, done:

```python
from preflight.checks import register, CheckContext
from preflight.models import Finding

@register
def check_negative_prices(ctx: CheckContext) -> list[Finding]:
    if "price" not in ctx.df.columns:
        return []
    n_bad = int((ctx.df["price"] < 0).sum())
    if not n_bad:
        return []
    return [Finding(
        check="negative_prices", severity="warn",
        title=f"{n_bad} negative prices",
        detail="Prices below zero are likely data-entry errors.",
        columns=["price"], fix="Investigate the source system.",
    )]
```

---

## Secrets hygiene

This repo is built so you cannot accidentally publish a key.

- `.env` and every common secret pattern (`*.pem`, `*.key`, `credentials.json`, `service-account*.json`, …) are in [`.gitignore`](.gitignore).
- `.env.example` is committed as a **template with no real values**, so collaborators know what to set.
- CI runs a **secret-scan job** that fails the build if a `.env` file becomes tracked or an API-key-shaped string is committed.

Before your first push:

```bash
git status --ignored | grep .env   # confirm .env shows as ignored
git ls-files | grep -i env         # should show ONLY .env.example
```

If you ever commit a key by accident: **revoke it immediately** at the provider console. Rewriting git history does not un-leak a key that has already been pushed.

---

## Limitations — read this

- **Flags suspicion, not guilt.** A genuinely strong legitimate feature can cross the threshold. The verdict is "review this", not "delete this". A human decides whether each column is knowable at prediction time.
- **Single-feature leakage only.** Leakage distributed across a *combination* of features is not detected. Multivariate detection is on the roadmap.
- **No temporal awareness.** It does not know your rows are time-ordered. For time-series, also verify your split is chronological.
- **Tabular only.** Not for images, text or audio.

---

## Roadmap

- [ ] Multivariate leakage detection (adversarial validation)
- [ ] Time-aware checks (chronological split validation)
- [ ] Train/serve drift mode (PSI / KS between two files)
- [ ] `pre-commit` hook
- [ ] Optional remediation knowledge base (the legitimate RAG use case)

---

## Contributing

Issues and PRs welcome. Please run `ruff check src tests` and `pytest` before opening a PR. New checks need a test proving they catch the issue *and* a test proving they do not fire on clean data — false positives are as harmful as misses here.

## License

MIT — see [LICENSE](LICENSE).
# preflight

# Contributing to PreFlight

Thanks for helping out.

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/preflight.git
cd preflight
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

## Before you open a PR

```bash
ruff check src tests
ruff format src tests
pytest --cov=preflight
```

## Adding a check

Checks are self-registering functions in `src/preflight/checks.py`:

```python
@register
def check_my_thing(ctx: CheckContext) -> list[Finding]:
    ...
    return [Finding(check="my_thing", severity="warn", title=..., detail=..., fix=...)]
```

**Every new check needs two tests:**

1. It fires on data containing the issue.
2. It does **not** fire on clean data.

The second is not optional. A checker that cries wolf gets ignored, and an
ignored checker is worse than no checker.

## Severity guidance

| Severity | Use when |
|---|---|
| `critical` | Metrics computed on this data are untrustworthy. Blocks the pipeline. |
| `warn` | Needs a human decision, but modeling can proceed. |
| `info` | Worth knowing; no action strictly required. |

Be conservative with `critical`. It exits non-zero and breaks builds.

## Secrets

Never commit `.env`, keys, or real customer data. CI has a secret-scan job that
will fail the build. Test fixtures must be synthetic.

"""Command-line interface for PreFlight.

Exit codes (designed for CI gating):
    0  GO or REVIEW
    2  STOP (critical issues)
    1  usage / runtime error
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from . import __version__
from .checks import Thresholds
from .core import audit
from .models import Report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="preflight",
        description=(
            "Pre-modeling data audit for tabular ML. Detects target leakage, "
            "duplicate rows, ID columns and other issues that silently inflate "
            "offline metrics."
        ),
        epilog="Exit code is 2 when the verdict is STOP, so it can gate CI.",
    )
    p.add_argument("data", help="path to a CSV or Parquet file")
    p.add_argument("--target", "-t", default=None, help="name of the target column")
    p.add_argument("--html", default=None, help="write an HTML report here")
    p.add_argument("--json", default=None, help="write a JSON report here")
    p.add_argument(
        "--exclude",
        default=None,
        help="comma-separated columns to ignore (e.g. 'user_id,notes')",
    )
    p.add_argument(
        "--fail-on",
        choices=["critical", "warn", "never"],
        default="critical",
        help="severity that triggers a non-zero exit (default: critical)",
    )
    p.add_argument(
        "--leakage-auc",
        type=float,
        default=Thresholds.leakage_auc,
        help=f"AUC above which a numeric feature is a leak suspect "
        f"(default: {Thresholds.leakage_auc})",
    )
    p.add_argument(
        "--leakage-purity",
        type=float,
        default=Thresholds.leakage_purity,
        help=f"category purity leak threshold (default: {Thresholds.leakage_purity})",
    )
    p.add_argument(
        "--ai",
        action="store_true",
        help="add a plain-English LLM summary (needs ANTHROPIC_API_KEY)",
    )
    p.add_argument("--quiet", "-q", action="store_true", help="suppress terminal output")
    p.add_argument("--version", action="version", version=f"preflight {__version__}")
    return p


def _load(path: str):
    import pandas as pd

    lowered = path.lower()
    if lowered.endswith((".parquet", ".pq")):
        return pd.read_parquet(path)
    if lowered.endswith((".tsv", ".tab")):
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def _resolve_exit(rep: Report, fail_on: str) -> int:
    if fail_on == "never":
        return 0
    if fail_on == "warn":
        return 2 if rep.verdict in ("STOP", "REVIEW") else 0
    return rep.exit_code


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        df = _load(args.data)
    except FileNotFoundError:
        print(f"error: file not found: {args.data}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"error: could not read {args.data}: {exc}", file=sys.stderr)
        return 1

    thresholds = Thresholds(
        leakage_auc=args.leakage_auc,
        leakage_purity=args.leakage_purity,
    )
    exclude = [c.strip() for c in args.exclude.split(",")] if args.exclude else None

    try:
        rep = audit(
            df,
            target=args.target,
            dataset_name=args.data.split("/")[-1],
            thresholds=thresholds,
            exclude=exclude,
        )
    except (KeyError, ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.ai:
        from .ai import attach_summary

        attach_summary(rep)

    if not args.quiet:
        rep.to_terminal()

    if args.html:
        rep.to_html(args.html)
        print(f"[written] HTML report -> {args.html}")
    if args.json:
        rep.to_json(args.json)
        print(f"[written] JSON report -> {args.json}")

    return _resolve_exit(rep, args.fail_on)


if __name__ == "__main__":
    raise SystemExit(main())

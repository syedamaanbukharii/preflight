"""Reproduce the headline claim: what leakage does to your metrics.

Trains the same model twice on the demo dataset -- once with the leaky columns
left in, once with them removed -- and prints the gap.

    python examples/leakage_impact.py

Requires scikit-learn:  pip install 'preflight-ml[dev]'
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

import pandas as pd

HERE = pathlib.Path(__file__).parent
CSV = HERE / "churn_demo.csv"


def main() -> int:
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.model_selection import cross_val_score
    except ImportError:
        print("scikit-learn is required: pip install 'preflight-ml[dev]'")
        return 1

    if not CSV.exists():
        print("demo data missing, generating it...")
        subprocess.run([sys.executable, str(HERE / "generate_demo_data.py")], check=True)

    df = pd.read_csv(CSV).drop_duplicates()
    y = df["churned"]

    def prep(cols: list[str]) -> pd.DataFrame:
        X = df[cols].copy()
        for c in X.columns:
            if not pd.api.types.is_numeric_dtype(X[c]):
                X[c] = X[c].astype("category")
        return X

    legit = ["tenure_months", "monthly_charges", "support_calls", "contract_type"]
    leaky = legit + ["account_status", "refund_amount"]

    model = HistGradientBoostingClassifier(random_state=0)
    auc_leaky = cross_val_score(model, prep(leaky), y, cv=5, scoring="roc_auc").mean()
    auc_clean = cross_val_score(model, prep(legit), y, cv=5, scoring="roc_auc").mean()

    print()
    print("=" * 66)
    print("  WHAT TARGET LEAKAGE DOES TO YOUR METRICS")
    print("=" * 66)
    print(f"  CV AUC WITH leaky features (what you'd report):  {auc_leaky:.3f}")
    print(f"  CV AUC WITHOUT leaks (production-realistic):     {auc_clean:.3f}")
    print(f"  Illusory gain PreFlight saves you from shipping: {auc_leaky - auc_clean:+.3f}")
    print("=" * 66)
    print()
    print("  The leaky model looks near-perfect offline and would collapse in")
    print("  production, because account_status and refund_amount are only known")
    print("  AFTER a customer churns.")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

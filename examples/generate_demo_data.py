"""Generate a synthetic customer-churn dataset with deliberately planted issues,
so we can verify PreFlight catches them.

Planted problems (what a real audit *should* flag):
  CRITICAL  target_leakage         -> account_status (post-outcome categorical)
  CRITICAL  target_leakage         -> refund_amount  (near-deterministic of churn)
  WARN      informative_missing    -> exit_survey_score (only filled for churners)
  WARN/CRIT duplicate_rows         -> 3% duplicated rows
  WARN      near_constant          -> data_version (all "v3")
  WARN      id_columns             -> customer_id (unique)
  INFO      high_cardinality       -> zip_code

Legit predictive signal (should NOT be flagged as leakage):
  tenure_months, monthly_charges, support_calls, contract_type
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
N = 6000

tenure = rng.integers(1, 72, N)
monthly = np.round(rng.normal(70, 25, N).clip(15, 150), 2)
support_calls = rng.poisson(1.2, N)
contract = rng.choice(["month-to-month", "one-year", "two-year"], N, p=[0.55, 0.25, 0.20])

# --- true churn driven by legit factors (with noise) -------------------------
logit = (
    -2.1
    + 0.9 * (contract == "month-to-month")
    - 0.02 * tenure
    + 0.012 * monthly
    + 0.35 * support_calls
    + rng.normal(0, 0.8, N)
)
p_churn = 1 / (1 + np.exp(-logit))
churned = (rng.random(N) < p_churn).astype(int)

df = pd.DataFrame({
    "customer_id": np.arange(100000, 100000 + N),          # ID-like
    "tenure_months": tenure,                                # legit
    "monthly_charges": monthly,                             # legit
    "support_calls": support_calls,                         # legit
    "contract_type": contract,                              # legit
    "zip_code": rng.integers(10000, 99999, N).astype(str),  # high-cardinality
    "data_version": "v3",                                   # constant
})

# --- LEAK 1: post-outcome categorical (only set after we know they churned) ---
df["account_status"] = np.where(churned == 1, "closed", "active")

# --- LEAK 2: near-deterministic numeric (refunds only issued on churn) --------
refund = np.where(churned == 1, rng.normal(120, 15, N), 0.0)
refund[rng.random(N) < 0.01] = 0.0   # a hair of noise so it's ~0.99, not exactly 1
df["refund_amount"] = np.round(refund, 2)

# --- LEAK 3 (subtle): exit survey only exists for churned customers -----------
exit_score = rng.normal(3, 1, N).clip(1, 5)
exit_score = np.where(churned == 1, exit_score, np.nan)   # missing => retained
# also blank out a few churners so it's not a perfect indicator
blank = (churned == 1) & (rng.random(N) < 0.1)
exit_score[blank] = np.nan
df["exit_survey_score"] = np.round(exit_score, 1)

df["churned"] = churned

# --- planted duplicate rows ---------------------------------------------------
dupes = df.sample(int(0.03 * N), random_state=1)
df = pd.concat([df, dupes], ignore_index=True)
df = df.sample(frac=1, random_state=2).reset_index(drop=True)

df.to_csv("/home/claude/preflight/churn_demo.csv", index=False)
print(f"wrote churn_demo.csv  shape={df.shape}  churn rate={df['churned'].mean():.2%}")

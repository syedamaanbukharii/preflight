"""Shared fixtures: synthetic datasets with known, planted properties."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    return np.random.default_rng(7)


@pytest.fixture
def clean_df() -> pd.DataFrame:
    """A well-behaved dataset that should audit to GO."""
    gen = np.random.default_rng(0)
    n = 4000
    df = pd.DataFrame(
        {
            "age": gen.integers(18, 80, n),
            "income": gen.normal(60000, 15000, n).round(2),
            "region": gen.choice(list("ABCDE"), n),
            "score": gen.normal(0, 1, n),
        }
    )
    logit = -1 + 0.02 * (df["age"] - 40) + 0.6 * df["score"] + gen.normal(0, 1, n)
    df["converted"] = (gen.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


@pytest.fixture
def leaky_df() -> pd.DataFrame:
    """Churn data with deliberately planted problems.

    Planted:
      target_leakage          -> account_status, refund_amount
      informative_missingness -> exit_survey_score
      duplicate_rows          -> ~3% duplicated
      near_constant           -> data_version
      id_columns              -> customer_id
      high_cardinality        -> zip_code (must NOT be flagged as leakage)
    Legit predictors that must stay unflagged:
      tenure_months, monthly_charges, support_calls, contract_type
    """
    gen = np.random.default_rng(7)
    n = 6000

    tenure = gen.integers(1, 72, n)
    monthly = np.round(gen.normal(70, 25, n).clip(15, 150), 2)
    support_calls = gen.poisson(1.2, n)
    contract = gen.choice(
        ["month-to-month", "one-year", "two-year"], n, p=[0.55, 0.25, 0.20]
    )

    logit = (
        -2.1
        + 0.9 * (contract == "month-to-month")
        - 0.02 * tenure
        + 0.012 * monthly
        + 0.35 * support_calls
        + gen.normal(0, 0.8, n)
    )
    churned = (gen.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": np.arange(100000, 100000 + n),
            "tenure_months": tenure,
            "monthly_charges": monthly,
            "support_calls": support_calls,
            "contract_type": contract,
            "zip_code": gen.integers(10000, 99999, n).astype(str),
            "data_version": "v3",
        }
    )

    # leak 1: post-outcome status
    df["account_status"] = np.where(churned == 1, "closed", "active")

    # leak 2: refunds only issued to churners
    refund = np.where(churned == 1, gen.normal(120, 15, n), 0.0)
    refund[gen.random(n) < 0.01] = 0.0
    df["refund_amount"] = np.round(refund, 2)

    # leak 3 (subtle): exit survey exists only for churners
    exit_score = gen.normal(3, 1, n).clip(1, 5)
    exit_score = np.where(churned == 1, exit_score, np.nan)
    exit_score[(churned == 1) & (gen.random(n) < 0.1)] = np.nan
    df["exit_survey_score"] = np.round(exit_score, 1)

    df["churned"] = churned

    dupes = df.sample(int(0.03 * n), random_state=1)
    df = pd.concat([df, dupes], ignore_index=True)
    return df.sample(frac=1, random_state=2).reset_index(drop=True)

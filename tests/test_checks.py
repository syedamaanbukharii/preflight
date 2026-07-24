"""Tests for detection accuracy: true positives AND absence of false positives."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from preflight import Thresholds, audit


class TestTargetLeakage:
    def test_detects_categorical_post_outcome_leak(self, leaky_df):
        rep = audit(leaky_df, target="churned")
        assert "account_status" in rep.flagged_columns("target_leakage")

    def test_detects_numeric_near_deterministic_leak(self, leaky_df):
        rep = audit(leaky_df, target="churned")
        assert "refund_amount" in rep.flagged_columns("target_leakage")

    def test_does_not_flag_high_cardinality_column(self, leaky_df):
        """Regression test: many tiny categories are trivially 'pure'."""
        df = leaky_df.copy()
        df["zip_code"] = df["zip_code"].astype(str)
        rep = audit(df, target="churned")
        assert "zip_code" not in rep.flagged_columns("target_leakage")

    def test_does_not_flag_legitimate_predictors(self, leaky_df):
        rep = audit(leaky_df, target="churned")
        flagged = rep.flagged_columns("target_leakage")
        for col in ("contract_type", "tenure_months", "monthly_charges"):
            assert col not in flagged

    def test_no_leakage_on_clean_data(self, clean_df):
        rep = audit(clean_df, target="converted")
        assert rep.flagged_columns("target_leakage") == set()

    def test_regression_leak(self):
        gen = np.random.default_rng(3)
        n = 3000
        x = gen.normal(0, 1, n)
        df = pd.DataFrame({"feat": x, "noise": gen.normal(0, 1, n)})
        df["price"] = 3 * x + gen.normal(0, 3, n)          # legit (~0.7 corr)
        df["price_x2"] = df["price"] * 2 + gen.normal(0, 0.01, n)  # leak
        rep = audit(df, target="price")
        assert rep.task_type == "regression"
        flagged = rep.flagged_columns("target_leakage")
        assert "price_x2" in flagged
        assert "feat" not in flagged

    def test_multiclass_leak(self):
        gen = np.random.default_rng(4)
        n = 1500
        label = gen.choice(["a", "b", "c"], n)
        df = pd.DataFrame(
            {
                "label": label,
                "mirror": label,                       # exact copy -> leak
                "noise": gen.normal(0, 1, n),
            }
        )
        rep = audit(df, target="label")
        assert rep.task_type == "multiclass"
        assert "mirror" in rep.flagged_columns("target_leakage")

    def test_threshold_is_configurable(self, clean_df):
        strict = Thresholds(leakage_auc=0.50, leakage_purity=0.10)
        rep = audit(clean_df, target="converted", thresholds=strict)
        assert len(rep.flagged_columns("target_leakage")) > 0


class TestStructuralChecks:
    def test_duplicates(self, leaky_df):
        rep = audit(leaky_df, target="churned")
        finding = rep.get("duplicate_rows")
        assert finding is not None
        assert finding.evidence["n_duplicates"] == 180

    def test_near_constant(self, leaky_df):
        rep = audit(leaky_df, target="churned")
        assert "data_version" in rep.flagged_columns("near_constant")

    def test_id_columns(self, leaky_df):
        rep = audit(leaky_df, target="churned")
        assert "customer_id" in rep.flagged_columns("id_columns")

    def test_continuous_float_not_treated_as_id(self, clean_df):
        """Regression test: near-unique floats are legitimate features."""
        rep = audit(clean_df, target="converted")
        assert "income" not in rep.flagged_columns("id_columns")

    def test_informative_missingness(self, leaky_df):
        rep = audit(leaky_df, target="churned")
        assert "exit_survey_score" in rep.flagged_columns("informative_missingness")

    def test_class_imbalance(self):
        gen = np.random.default_rng(5)
        n = 20000
        df = pd.DataFrame({"x": gen.normal(0, 1, n)})
        df["y"] = 0
        df.loc[df.index[:5], "y"] = 1        # 0.025% minority
        rep = audit(df, target="y")
        finding = rep.get("class_imbalance")
        assert finding is not None
        assert finding.severity == "critical"

    def test_missing_target(self, clean_df):
        df = clean_df.copy()
        df.loc[df.index[:50], "converted"] = np.nan
        rep = audit(df, target="converted")
        assert rep.get("missing_target").evidence["n_missing"] == 50


class TestVerdict:
    def test_stop_on_leak(self, leaky_df):
        rep = audit(leaky_df, target="churned")
        assert rep.verdict == "STOP"
        assert rep.exit_code == 2

    def test_go_on_clean(self, clean_df):
        rep = audit(clean_df, target="converted")
        assert rep.verdict == "GO"
        assert rep.exit_code == 0

    def test_review_when_only_warnings(self, clean_df):
        df = clean_df.copy()
        df["constant_col"] = "same"
        rep = audit(df, target="converted")
        assert rep.verdict == "REVIEW"
        assert rep.exit_code == 0


class TestAPIContract:
    def test_audit_without_target(self, clean_df):
        rep = audit(clean_df)
        assert rep.target is None
        assert rep.task_type is None
        assert rep.get("target_leakage") is None

    def test_exclude_columns(self, leaky_df):
        rep = audit(leaky_df, target="churned", exclude=["account_status"])
        assert "account_status" not in rep.flagged_columns("target_leakage")

    def test_bad_target_raises(self, clean_df):
        with pytest.raises(KeyError, match="not found"):
            audit(clean_df, target="does_not_exist")

    def test_empty_df_raises(self):
        with pytest.raises(ValueError, match="empty"):
            audit(pd.DataFrame())

    def test_non_dataframe_raises(self):
        with pytest.raises(TypeError):
            audit([1, 2, 3])

    def test_task_inference(self, leaky_df, clean_df):
        assert audit(leaky_df, target="churned").task_type == "binary"
        assert audit(clean_df, target="income").task_type == "regression"


class TestDtypeRobustness:
    """pandas 3.x added a dedicated `str` dtype; `dtype == object` misses it."""

    def test_string_dtype_detected_as_categorical(self):
        from preflight.stats import is_categorical_like

        s = pd.Series(["a", "b", "c"] * 10)
        assert is_categorical_like(s)
        assert is_categorical_like(s.astype("category"))
        assert not is_categorical_like(pd.Series([1.0, 2.0, 3.0] * 10))
        assert not is_categorical_like(pd.Series([1, 2, 3] * 10))

    def test_high_cardinality_found_on_string_column(self):
        gen = np.random.default_rng(11)
        n = 2000
        df = pd.DataFrame(
            {
                "city": gen.choice([f"city_{i}" for i in range(80)], n),
                "num": gen.normal(0, 1, n),
            }
        )
        df["y"] = (gen.random(n) < 0.4).astype(int)
        rep = audit(df, target="y")
        assert "city" in rep.flagged_columns("high_cardinality")

    def test_string_id_column_detected(self):
        n = 500
        df = pd.DataFrame(
            {
                "uuid": [f"id-{i:06d}" for i in range(n)],
                "x": np.random.default_rng(1).normal(0, 1, n),
            }
        )
        df["y"] = (np.arange(n) % 2).astype(int)
        rep = audit(df, target="y")
        assert "uuid" in rep.flagged_columns("id_columns")

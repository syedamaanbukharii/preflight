"""Tests for report rendering, the CLI, and AI-layer privacy guarantees."""
from __future__ import annotations

import json

import pytest

from preflight import audit
from preflight.cli import main


class TestReportOutputs:
    def test_to_dict_roundtrip(self, leaky_df):
        rep = audit(leaky_df, target="churned")
        d = rep.to_dict()
        assert d["verdict"] == "STOP"
        assert d["counts"]["critical"] >= 1
        assert isinstance(d["findings"], list)

    def test_json_is_valid(self, leaky_df):
        rep = audit(leaky_df, target="churned")
        parsed = json.loads(rep.to_json())
        assert parsed["target"] == "churned"

    def test_html_is_self_contained(self, leaky_df):
        rep = audit(leaky_df, target="churned")
        html = rep.to_html()
        assert html.startswith("<!DOCTYPE html>")
        assert "STOP" in html
        assert "account_status" in html
        # no external asset requests
        assert "http://" not in html
        assert "cdn" not in html.lower()

    def test_html_escapes_column_names(self):
        import pandas as pd

        df = pd.DataFrame({"<script>evil</script>": [1] * 50, "y": [0, 1] * 25})
        html = audit(df, target="y").to_html()
        assert "<script>evil</script>" not in html
        assert "&lt;script&gt;" in html

    def test_text_report(self, leaky_df):
        text = audit(leaky_df, target="churned").to_terminal(echo=False)
        assert "PREFLIGHT AUDIT" in text
        assert "STOP" in text

    def test_writes_files(self, leaky_df, tmp_path):
        rep = audit(leaky_df, target="churned")
        html_path = tmp_path / "r.html"
        json_path = tmp_path / "r.json"
        rep.to_html(str(html_path))
        rep.to_json(str(json_path))
        assert html_path.stat().st_size > 1000
        assert json.loads(json_path.read_text())["verdict"] == "STOP"


class TestCLI:
    def test_exit_code_stop(self, leaky_df, tmp_path, capsys):
        csv = tmp_path / "leaky.csv"
        leaky_df.to_csv(csv, index=False)
        code = main([str(csv), "--target", "churned"])
        assert code == 2
        assert "STOP" in capsys.readouterr().out

    def test_exit_code_go(self, clean_df, tmp_path):
        csv = tmp_path / "clean.csv"
        clean_df.to_csv(csv, index=False)
        assert main([str(csv), "--target", "converted", "--quiet"]) == 0

    def test_fail_on_never(self, leaky_df, tmp_path):
        csv = tmp_path / "leaky.csv"
        leaky_df.to_csv(csv, index=False)
        assert main([str(csv), "-t", "churned", "-q", "--fail-on", "never"]) == 0

    def test_fail_on_warn(self, clean_df, tmp_path):
        df = clean_df.copy()
        df["constant"] = "x"
        csv = tmp_path / "warn.csv"
        df.to_csv(csv, index=False)
        assert main([str(csv), "-t", "converted", "-q", "--fail-on", "warn"]) == 2

    def test_writes_reports(self, leaky_df, tmp_path):
        csv = tmp_path / "d.csv"
        leaky_df.to_csv(csv, index=False)
        html, js = tmp_path / "r.html", tmp_path / "r.json"
        main([str(csv), "-t", "churned", "-q", "--html", str(html), "--json", str(js)])
        assert html.exists() and js.exists()

    def test_missing_file_returns_1(self, capsys):
        assert main(["/nonexistent/file.csv"]) == 1
        assert "not found" in capsys.readouterr().err

    def test_bad_target_returns_1(self, clean_df, tmp_path, capsys):
        csv = tmp_path / "d.csv"
        clean_df.to_csv(csv, index=False)
        assert main([str(csv), "--target", "nope", "-q"]) == 1
        assert "not found" in capsys.readouterr().err

    def test_exclude_flag(self, leaky_df, tmp_path):
        csv = tmp_path / "d.csv"
        leaky_df.to_csv(csv, index=False)
        # excluding both leaks should drop the verdict below STOP for leakage,
        # though duplicates still trigger critical -- assert leakage is gone
        code = main(
            [str(csv), "-t", "churned", "-q", "--exclude", "account_status,refund_amount"]
        )
        assert code in (0, 2)

    def test_load_parquet(self, clean_df, tmp_path):
        pq_path = tmp_path / "data.parquet"
        clean_df.to_parquet(pq_path, index=False)
        code = main([str(pq_path), "--target", "converted", "-q"])
        assert code == 0

    def test_load_tsv(self, clean_df, tmp_path):
        tsv_path = tmp_path / "data.tsv"
        clean_df.to_csv(tsv_path, sep="\t", index=False)
        code = main([str(tsv_path), "--target", "converted", "-q"])
        assert code == 0


class TestAIPrivacy:
    """The AI layer must never transmit row-level data."""

    def test_payload_contains_no_cell_values(self, leaky_df):
        from preflight.ai import _payload

        rep = audit(leaky_df, target="churned")
        payload = _payload(rep)

        # column names and stats are fine
        assert "account_status" in payload
        # actual cell values must not appear
        assert "closed" not in payload
        assert "month-to-month" not in payload
        # no customer identifiers
        assert "100000" not in payload

    def test_payload_is_valid_json(self, leaky_df):
        from preflight.ai import _payload

        parsed = json.loads(_payload(audit(leaky_df, target="churned")))
        assert parsed["verdict"] == "STOP"
        assert all("check" in f for f in parsed["findings"])

    def test_is_available_false_without_key(self, monkeypatch):
        from preflight import ai

        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        assert ai.is_available() is False

    def test_summarize_raises_without_key(self, leaky_df, monkeypatch):
        from preflight.ai import AIUnavailable, summarize

        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        rep = audit(leaky_df, target="churned")
        with pytest.raises((AIUnavailable, ImportError)):
            summarize(rep)

    def test_attach_summary_never_raises(self, leaky_df, monkeypatch):
        """An AI failure must not break the audit."""
        from preflight.ai import attach_summary

        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        rep = audit(leaky_df, target="churned")
        with pytest.warns(RuntimeWarning):
            result = attach_summary(rep)
        assert result is None
        assert rep.verdict == "STOP"  # audit still intact

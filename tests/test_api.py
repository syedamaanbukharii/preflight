from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient

from preflight.api import app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_audit_endpoint_json(client, leaky_df):
    # Convert leaky_df to CSV in memory
    buf = io.BytesIO()
    leaky_df.to_csv(buf, index=False)
    buf.seek(0)

    files = {"file": ("leaky.csv", buf, "text/csv")}
    data = {"target": "churned"}

    response = client.post("/audit", files=files, data=data)
    assert response.status_code == 200
    res_json = response.json()
    assert res_json["verdict"] == "STOP"
    findings = res_json["findings"]
    assert any("account_status" in f.get("columns", []) for f in findings)


def test_audit_endpoint_html(client, leaky_df):
    buf = io.BytesIO()
    leaky_df.to_csv(buf, index=False)
    buf.seek(0)

    files = {"file": ("leaky.csv", buf, "text/csv")}
    data = {"target": "churned"}

    response = client.post("/audit/html", files=files, data=data)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "STOP" in response.text


def test_audit_endpoint_with_exclude(client, leaky_df):
    buf = io.BytesIO()
    leaky_df.to_csv(buf, index=False)
    buf.seek(0)

    # Exclude the leaked columns and verify that target_leakage doesn't contain them
    files = {"file": ("leaky.csv", buf, "text/csv")}
    data = {
        "target": "churned",
        "exclude": "account_status,refund_amount",
    }

    response = client.post("/audit", files=files, data=data)
    assert response.status_code == 200
    res_json = response.json()

    # Let's check target_leakage finding
    leakage_finding = None
    for f in res_json["findings"]:
        if f["check"] == "target_leakage":
            leakage_finding = f

    if leakage_finding:
        cols = leakage_finding["columns"]
        assert "account_status" not in cols
        assert "refund_amount" not in cols


def test_audit_endpoint_custom_thresholds(client, clean_df):
    buf = io.BytesIO()
    clean_df.to_csv(buf, index=False)
    buf.seek(0)

    # With very strict thresholds, even clean data should trigger leakage warnings/criticals
    files = {"file": ("clean.csv", buf, "text/csv")}
    data = {
        "target": "converted",
        "leakage_auc": "0.50",
        "leakage_purity": "0.10",
        "leakage_spearman": "0.10",
    }

    response = client.post("/audit", files=files, data=data)
    assert response.status_code == 200
    res_json = response.json()
    assert res_json["verdict"] in ("STOP", "REVIEW")


def test_audit_invalid_file_format(client):
    files = {"file": ("bad.parquet", io.BytesIO(b"not a parquet file"), "application/octet-stream")}
    response = client.post("/audit", files=files)
    # fastapi/pandas parser error leads to 400
    assert response.status_code == 400


def test_audit_missing_target_key(client, clean_df):
    buf = io.BytesIO()
    clean_df.to_csv(buf, index=False)
    buf.seek(0)

    files = {"file": ("clean.csv", buf, "text/csv")}
    data = {"target": "non_existent_column"}

    response = client.post("/audit", files=files, data=data)
    assert response.status_code == 400
    assert "not found" in response.json()["detail"].lower()

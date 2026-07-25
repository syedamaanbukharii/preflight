"""OPTIONAL FastAPI service exposing PreFlight over HTTP.

Install the extra first:

    pip install 'preflight-ml[api]'
    uvicorn preflight.api:app --reload

Endpoints
---------
GET  /health         liveness probe
POST /audit          multipart CSV upload -> JSON report
POST /audit/html     multipart CSV upload -> rendered HTML report

Uploaded files are parsed in memory and never written to disk.
"""
from __future__ import annotations

import io

try:
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.responses import HTMLResponse
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "FastAPI is not installed. Install the optional extra: "
        "pip install 'preflight-ml[api]'"
    ) from exc

import pandas as pd

from . import __version__
from .checks import Thresholds
from .core import audit

app = FastAPI(
    title="PreFlight",
    version=__version__,
    description="Pre-modeling data audit for tabular ML.",
)

MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB


def _read_upload(raw: bytes, filename: str) -> pd.DataFrame:
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "file too large (limit 100 MB)")
    buffer = io.BytesIO(raw)
    try:
        if filename.lower().endswith((".parquet", ".pq")):
            return pd.read_parquet(buffer)
        if filename.lower().endswith((".tsv", ".tab")):
            return pd.read_csv(buffer, sep="\t")
        return pd.read_csv(buffer)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"could not parse file: {exc}") from exc


def _run(
    df: pd.DataFrame,
    filename: str,
    target: str | None,
    leakage_auc: float,
    leakage_purity: float,
    leakage_spearman: float,
    exclude: str | None = None,
):
    exclude_list = [c.strip() for c in exclude.split(",")] if exclude else None
    try:
        return audit(
            df,
            target=target or None,
            dataset_name=filename,
            thresholds=Thresholds(
                leakage_auc=leakage_auc,
                leakage_purity=leakage_purity,
                leakage_spearman=leakage_spearman,
            ),
            exclude=exclude_list,
        )
    except (KeyError, ValueError, TypeError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/audit")
async def audit_endpoint(
    file: UploadFile = File(...),
    target: str = Form(""),
    leakage_auc: float = Form(Thresholds.leakage_auc),
    leakage_purity: float = Form(Thresholds.leakage_purity),
    leakage_spearman: float = Form(Thresholds.leakage_spearman),
    exclude: str = Form(""),
) -> dict:
    df = _read_upload(await file.read(), file.filename or "upload.csv")
    report = _run(
        df,
        file.filename or "upload.csv",
        target,
        leakage_auc,
        leakage_purity,
        leakage_spearman,
        exclude,
    )
    return report.to_dict()


@app.post("/audit/html", response_class=HTMLResponse)
async def audit_html_endpoint(
    file: UploadFile = File(...),
    target: str = Form(""),
    leakage_auc: float = Form(Thresholds.leakage_auc),
    leakage_purity: float = Form(Thresholds.leakage_purity),
    leakage_spearman: float = Form(Thresholds.leakage_spearman),
    exclude: str = Form(""),
) -> HTMLResponse:
    df = _read_upload(await file.read(), file.filename or "upload.csv")
    report = _run(
        df,
        file.filename or "upload.csv",
        target,
        leakage_auc,
        leakage_purity,
        leakage_spearman,
        exclude,
    )
    return HTMLResponse(content=report.to_html())

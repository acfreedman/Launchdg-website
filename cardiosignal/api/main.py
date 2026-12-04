"""CardioSignal HTTP API (prototype).

Run:  uvicorn api.main:app --reload     (from the cardiosignal/ folder)
Docs: http://localhost:8000/docs

Endpoints
---------
POST /v1/features       raw ECG/PPG/accelerometer window -> one feature record
POST /v1/analyze        feature records (JSON)           -> scores, alerts, trends
POST /v1/analyze/csv    feature CSV upload               -> same
POST /v1/analyze/apple  Apple Health export.xml upload   -> same

This prototype is stateless: each analyze call rebuilds the baseline from the
records sent. A production service would keep one engine per person.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cardiosignal import __version__  # noqa: E402
from cardiosignal.config import EngineConfig  # noqa: E402
from cardiosignal.engine import analyze  # noqa: E402
from cardiosignal.io.wearables import load_apple_health, load_feature_csv  # noqa: E402
from cardiosignal.patterns import PATTERN_BY_ID, SAFETY_NOTE  # noqa: E402
from cardiosignal.processing import extract_window_features  # noqa: E402

app = FastAPI(title="CardioSignal API", version=__version__,
              description="Experimental physiological anomaly scoring. Research use only. "
                          + SAFETY_NOTE)


def _clean(obj):
    """Make numpy/pandas values JSON-safe (NaN -> None)."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, (np.floating, float)):
        return None if not math.isfinite(float(obj)) else round(float(obj), 4)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


class WindowIn(BaseModel):
    ecg: list[float] | None = None
    fs_ecg: float | None = None
    ppg: list[float] | None = None
    fs_ppg: float | None = None
    acc: list[list[float]] | None = Field(None, description="(n, 3) accelerometer in g")
    fs_acc: float | None = None
    extra: dict[str, float] | None = Field(None, description="device-measured values, e.g. spo2, skin_temp")


class AnalyzeIn(BaseModel):
    records: list[dict] = Field(..., description="feature records with a 'timestamp' field")
    sensitivity: float = 1.0
    include_records: bool = False


def _respond(df: pd.DataFrame, sensitivity: float = 1.0, include_records: bool = False) -> dict:
    if len(df) < 2:
        raise HTTPException(422, "Need at least two records.")
    res = analyze(df, EngineConfig(sensitivity=sensitivity))
    alerts = []
    for a in res.alerts:
        a = dict(a)
        a["follow_up"] = [PATTERN_BY_ID[p].follow_up for p in a["patterns"] if p in PATTERN_BY_ID]
        alerts.append(a)
    trends = {k: v for k, v in res.trends["findings"].items()}
    out = {"output_type": "experimental physiological anomaly score (not a diagnosis)",
           "safety_note": SAFETY_NOTE, "summary": res.summary, "alerts": alerts, "trends": trends}
    if include_records:
        cols = ["timestamp", "score", "score_lo", "score_hi", "confidence", "level", "patterns",
                "signal_quality", "at_rest"]
        out["records"] = res.records[cols].to_dict("records")
    return _clean(out)


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


@app.post("/v1/features")
def features(w: WindowIn):
    if not (w.ecg or w.ppg):
        raise HTTPException(422, "Provide at least an ECG or a PPG signal.")
    rec = extract_window_features(
        ecg=np.array(w.ecg) if w.ecg else None, fs_ecg=w.fs_ecg,
        ppg=np.array(w.ppg) if w.ppg else None, fs_ppg=w.fs_ppg,
        acc=np.array(w.acc) if w.acc else None, fs_acc=w.fs_acc, extra=w.extra)
    return _clean(rec)


@app.post("/v1/analyze")
def analyze_json(body: AnalyzeIn):
    return _respond(pd.DataFrame(body.records), body.sensitivity, body.include_records)


@app.post("/v1/analyze/csv")
async def analyze_csv(file: UploadFile = File(...), sensitivity: float = 1.0):
    try:
        df = load_feature_csv(file.file)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return _respond(df, sensitivity)


@app.post("/v1/analyze/apple")
async def analyze_apple(file: UploadFile = File(...), since: str | None = None,
                        sensitivity: float = 1.0):
    try:
        df = load_apple_health(file.file, since=since)
    except (ValueError, Exception) as e:  # malformed XML raises ParseError
        raise HTTPException(422, f"Could not read Apple Health export: {e}")
    return _respond(df, sensitivity)

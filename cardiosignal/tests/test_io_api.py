import io

import pandas as pd
from fastapi.testclient import TestClient

from api.main import app
from cardiosignal.io.wearables import load_apple_health, load_feature_csv
from cardiosignal.simulate import simulate_person, simulate_waveforms

APPLE_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<HealthData locale="en_US">
 <Record type="HKQuantityTypeIdentifierHeartRate" unit="count/min" startDate="2026-03-01 08:01:00 -0700" endDate="2026-03-01 08:01:00 -0700" value="62"/>
 <Record type="HKQuantityTypeIdentifierHeartRate" unit="count/min" startDate="2026-03-01 08:03:00 -0700" endDate="2026-03-01 08:03:00 -0700" value="64"/>
 <Record type="HKQuantityTypeIdentifierOxygenSaturation" unit="%" startDate="2026-03-01 08:02:00 -0700" endDate="2026-03-01 08:02:00 -0700" value="0.97"/>
 <Record type="HKQuantityTypeIdentifierHeartRateVariabilitySDNN" unit="ms" startDate="2026-03-01 08:12:00 -0700" endDate="2026-03-01 08:13:00 -0700" value="48.5"/>
 <Record type="HKCategoryTypeIdentifierSleepAnalysis" startDate="2026-03-01 00:00:00 -0700" endDate="2026-03-01 06:30:00 -0700" value="HKCategoryValueSleepAnalysisAsleepCore"/>
 <Record type="HKQuantityTypeIdentifierStepCount" unit="count" startDate="2026-03-01 08:10:00 -0700" endDate="2026-03-01 08:14:00 -0700" value="400"/>
</HealthData>"""


def test_apple_health_parser():
    df = load_apple_health(APPLE_XML)
    first = df.iloc[0]
    assert first["heart_rate"] == 63 and abs(first["spo2"] - 97) < 1e-9
    assert df["hrv_sdnn"].dropna().iloc[0] == 48.5
    assert df.loc[df["timestamp"] == pd.Timestamp("2026-03-01 08:10"), "activity"].iloc[0] > 0.1


def test_csv_aliases():
    csv = "time,HR,SpO2,quality\n2026-01-01 00:00,60,97,0.9\n2026-01-01 00:05,61,96,0.9\n"
    df = load_feature_csv(io.StringIO(csv))
    assert list(df.columns) == ["timestamp", "heart_rate", "spo2", "signal_quality"]


def test_api_endpoints():
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    w = simulate_waveforms(30, 250, hr=72, seed=1)
    r = c.post("/v1/features", json={"ecg": w["ecg"].tolist(), "fs_ecg": 250,
                                      "ppg": w["ppg"].tolist(), "fs_ppg": 250})
    assert r.status_code == 200 and abs(r.json()["heart_rate"] - 72) < 3
    d = simulate_person(days=8, seed=2).drop(columns=["truth_event"])
    d["timestamp"] = d["timestamp"].astype(str)
    r = c.post("/v1/analyze", json={"records": d.to_dict("records"), "include_records": True})
    body = r.json()
    assert r.status_code == 200 and "experimental" in body["output_type"]
    assert len(body["records"]) == len(d)
    r = c.post("/v1/analyze/apple", files={"file": ("export.xml", APPLE_XML)})
    assert r.status_code == 200

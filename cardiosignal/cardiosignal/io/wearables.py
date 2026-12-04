"""Import wearable data into the engine's feature-record format.

Two routes:

* `load_feature_csv` - any device, via a simple CSV (see FEATURE_CSV_HELP).
* `load_apple_health` - the `export.xml` from the iPhone Health app
  (Health > profile picture > Export All Health Data). Apple Watch stores
  summary values (heart rate every few minutes, HRV a few times a day,
  overnight SpO2 and wrist temperature) rather than raw waveforms, so
  ECG/PPG-derived features such as pulse arrival time are not available
  from this route. The engine scores whatever is present.
"""

from __future__ import annotations

import io
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import FEATURES

FEATURE_CSV_HELP = (
    "CSV with a `timestamp` column and any of: "
    + ", ".join(FEATURES)
    + ". Optional context columns: activity (g), signal_quality (0-1), asleep (0/1). "
    "One row per time window (for example every 5 minutes); blanks are allowed."
)

ALIASES = {
    "time": "timestamp", "datetime": "timestamp", "date": "timestamp",
    "hr": "heart_rate", "heartrate": "heart_rate", "pulse": "heart_rate",
    "rmssd": "hrv_rmssd", "sdnn": "hrv_sdnn", "hrv": "hrv_sdnn",
    "oxygen_saturation": "spo2", "spo2_pct": "spo2",
    "temperature": "skin_temp", "wrist_temp": "skin_temp", "temp": "skin_temp",
    "systolic": "sbp", "diastolic": "dbp", "respiratory_rate": "resp_rate",
    "quality": "signal_quality", "sleep": "asleep",
}


def load_feature_csv(src) -> pd.DataFrame:
    df = pd.read_csv(src)
    df.columns = [ALIASES.get(c.strip().lower(), c.strip().lower()) for c in df.columns]
    if "timestamp" not in df:
        raise ValueError("CSV needs a 'timestamp' column. " + FEATURE_CSV_HELP)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    known = [c for c in df.columns if c in FEATURES]
    if not known:
        raise ValueError("No recognised signal columns. " + FEATURE_CSV_HELP)
    for c in known + [c for c in ("activity", "signal_quality") if c in df]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.sort_values("timestamp").reset_index(drop=True)


# ----------------------------------------------------------------------
APPLE_TYPES = {
    "HKQuantityTypeIdentifierHeartRate": ("heart_rate", 1.0),
    "HKQuantityTypeIdentifierHeartRateVariabilitySDNN": ("hrv_sdnn", 1.0),
    "HKQuantityTypeIdentifierOxygenSaturation": ("spo2", 100.0),   # stored as a fraction
    "HKQuantityTypeIdentifierAppleSleepingWristTemperature": ("skin_temp", 1.0),
    "HKQuantityTypeIdentifierRespiratoryRate": ("resp_rate", 1.0),
    "HKQuantityTypeIdentifierBloodPressureSystolic": ("sbp", 1.0),
    "HKQuantityTypeIdentifierBloodPressureDiastolic": ("dbp", 1.0),
    "HKQuantityTypeIdentifierStepCount": ("_steps", 1.0),
}
SLEEP_TYPE = "HKCategoryTypeIdentifierSleepAnalysis"


def load_apple_health(src, freq: str = "5min", since: str | None = None) -> pd.DataFrame:
    """Parse an Apple Health export.xml into 5-minute feature records.

    `src` may be a path or a file-like object. `since` (e.g. "2026-09-01")
    skips older records, which keeps multi-year exports fast.
    """
    if isinstance(src, (str, Path)):
        stream = open(src, "rb")
    elif isinstance(src, bytes):
        stream = io.BytesIO(src)
    else:
        stream = src
    since_ts = pd.Timestamp(since) if since else None
    values: dict[str, list] = {}
    sleep: list[tuple] = []
    for _, el in ET.iterparse(stream, events=("end",)):
        if el.tag != "Record":
            continue
        typ = el.get("type")
        if typ in APPLE_TYPES or typ == SLEEP_TYPE:
            start = pd.Timestamp(el.get("startDate")).tz_localize(None) \
                if el.get("startDate") else None
            if start is not None and (since_ts is None or start >= since_ts):
                if typ == SLEEP_TYPE:
                    if "Asleep" in (el.get("value") or ""):
                        end = pd.Timestamp(el.get("endDate")).tz_localize(None)
                        sleep.append((start, end))
                else:
                    name, mult = APPLE_TYPES[typ]
                    try:
                        values.setdefault(name, []).append((start, float(el.get("value")) * mult))
                    except (TypeError, ValueError):
                        pass
        el.clear()

    if not values:
        raise ValueError("No supported Apple Health records found.")
    series = {}
    for name, pts in values.items():
        s = pd.DataFrame(pts, columns=["t", "v"]).set_index("t")["v"].sort_index()
        series[name] = s.resample(freq).sum() if name == "_steps" else s.resample(freq).mean()
    df = pd.DataFrame(series)

    # Context: steps per window as an activity proxy (Apple does not export
    # accelerometer data); sleep intervals from the sleep analysis.
    if "_steps" in df:
        df["activity"] = np.where(df["_steps"].fillna(0) > 40, 0.2, 0.02)
        df = df.drop(columns="_steps")
    df["asleep"] = False
    for st, en in sleep:
        df.loc[(df.index >= st.floor(freq)) & (df.index < en), "asleep"] = True
    # Apple's values are already quality-filtered on the watch.
    df["signal_quality"] = 0.9
    sig_cols = [c for c in df.columns if c in FEATURES]
    df = df[df[sig_cols].notna().any(axis=1)]
    return df.rename_axis("timestamp").reset_index()

"""Load real recordings from PhysioNet and turn them into engine features.

Records are streamed directly from physionet.org with `wfdb` (no account is
needed for these open-access databases). Credentialed databases such as
MIMIC-IV Waveform need a PhysioNet account and a signed data-use agreement;
download those separately and pass a local path instead of `pn_dir`.

Presets
-------
ptt    Pulse Transit Time PPG (v1.1.0): 22 healthy adults, ECG + PPG + accelerometer
       while sitting, walking and running. The closest open dataset to a wrist wearable.
bidmc  BIDMC PPG and Respiration: 53 ICU patients, ECG + PPG, 8 minutes each.
afdb   MIT-BIH Atrial Fibrillation Database: 23 long ECG recordings with
       expert rhythm annotations (atrial fibrillation vs other rhythms).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PRESETS = {
    "ptt": {"db": "pulse-transit-time-ppg/1.1.0", "ecg": "ecg", "ppg": "pleth_1",
            "acc": ("a_x", "a_y", "a_z"),
            "example_records": ["s1_sit", "s1_walk", "s1_run", "s2_sit", "s2_walk", "s2_run"]},
    "bidmc": {"db": "bidmc/1.0.0", "ecg": "II,", "ppg": "PLETH,", "acc": None,
              "example_records": [f"bidmc{i:02d}" for i in range(1, 11)]},
    "afdb": {"db": "afdb/1.0.0", "ecg": "ECG1", "ppg": None, "acc": None,
             "example_records": ["04015", "04043", "04048", "04126", "04746", "04908",
                                 "05091", "05121", "05261", "06426", "06453", "06995",
                                 "07162", "07859", "07879", "07910", "08215", "08219",
                                 "08378", "08405", "08434", "08455"]},
}


@dataclass
class Recording:
    name: str
    fs: float
    ecg: np.ndarray | None
    ppg: np.ndarray | None
    acc: np.ndarray | None
    start_s: float
    rhythm: pd.DataFrame | None = None   # columns: start_s, end_s, rhythm


def _channel(sig, names, wanted):
    if wanted is None:
        return None
    for i, n in enumerate(names):
        if n.strip().rstrip(",") == wanted.strip().rstrip(","):
            return sig[:, i].astype(float)
    return None


def load(preset: str, record: str, start_s: float = 0.0, duration_s: float | None = 300.0,
         local_dir: str | None = None) -> Recording:
    import wfdb

    cfg = PRESETS[preset]
    path = f"{local_dir}/{record}" if local_dir else f"physionet://{cfg['db']}/{record}"
    header = wfdb.rdheader(path)
    fs = float(header.fs)
    sampfrom = int(start_s * fs)
    sampto = header.sig_len if duration_s is None else min(header.sig_len, sampfrom + int(duration_s * fs))
    rec = wfdb.rdrecord(path, sampfrom=sampfrom, sampto=sampto)
    names = rec.sig_name
    sig = rec.p_signal
    ecg = _channel(sig, names, cfg["ecg"])
    ppg = _channel(sig, names, cfg["ppg"])
    acc = None
    if cfg["acc"]:
        cols = [_channel(sig, names, a) for a in cfg["acc"]]
        if all(c is not None for c in cols):
            acc = np.column_stack(cols)
            # Convert to g if the device recorded m/s^2.
            if np.nanmedian(np.linalg.norm(acc, axis=1)) > 5:
                acc = acc / 9.81
    rhythm = None
    if preset == "afdb":
        rhythm = afdb_rhythm(path, header.sig_len, fs)
    return Recording(record, fs, ecg, ppg, acc, start_s, rhythm)


def afdb_rhythm(path: str, sig_len: int, fs: float) -> pd.DataFrame:
    """Rhythm intervals from the .atr annotation (e.g. '(AFIB', '(N')."""
    import wfdb

    ann = wfdb.rdann(path, "atr")
    starts = np.array(ann.sample) / fs
    labels = [a.strip("(") for a in ann.aux_note]
    ends = list(starts[1:]) + [sig_len / fs]
    return pd.DataFrame({"start_s": starts, "end_s": ends, "rhythm": labels})


def rhythm_at(rhythm: pd.DataFrame, t0: float, t1: float) -> str | None:
    """Majority rhythm label over [t0, t1)."""
    if rhythm is None or rhythm.empty:
        return None
    ov = (np.minimum(rhythm["end_s"], t1) - np.maximum(rhythm["start_s"], t0)).clip(lower=0)
    if ov.max() <= 0:
        return None
    return rhythm["rhythm"].iloc[int(np.argmax(ov.values))]


def to_feature_records(recording: Recording, window_s: float = 60.0,
                       start_time: str = "2026-01-01 08:00") -> pd.DataFrame:
    """Slide a window over the recording and extract one feature row per window."""
    from ..processing import extract_window_features

    fs = recording.fs
    n = len(recording.ecg if recording.ecg is not None else recording.ppg)
    step = int(window_s * fs)
    rows = []
    t0 = pd.Timestamp(start_time)
    for i in range(0, n - step + 1, step):
        sl = slice(i, i + step)
        feats = extract_window_features(
            ecg=None if recording.ecg is None else recording.ecg[sl], fs_ecg=fs,
            ppg=None if recording.ppg is None else recording.ppg[sl], fs_ppg=fs,
            acc=None if recording.acc is None else recording.acc[sl], fs_acc=fs,
        )
        ws = recording.start_s + i / fs
        feats["timestamp"] = t0 + pd.Timedelta(seconds=ws)
        feats["window_start_s"] = ws
        if recording.rhythm is not None:
            feats["reference_rhythm"] = rhythm_at(recording.rhythm, ws, ws + window_s)
        rows.append(feats)
    return pd.DataFrame(rows)

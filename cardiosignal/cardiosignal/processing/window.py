"""Turn one window of raw wearable waveforms into a feature record.

A "window" is typically 30-120 seconds of synchronised ECG, PPG and
accelerometer data. The output is one row for the baseline/anomaly engine.
"""

from __future__ import annotations

import numpy as np

from .bp import BPCalibration, pulse_arrival_times
from .ecg import process_ecg
from .ppg import process_ppg


def activity_level(acc: np.ndarray | None) -> float:
    """Accelerometer activity in g: std of the vector magnitude.

    `acc` is (n, 3) in g, or a 1-D magnitude signal.
    """
    if acc is None:
        return float("nan")
    acc = np.asarray(acc, dtype=float)
    mag = np.linalg.norm(acc, axis=1) if acc.ndim == 2 else acc
    return float(np.std(mag))


def _dominant_freq(x: np.ndarray, fs: float, lo: float = 0.5, hi: float = 4.0) -> float:
    x = np.asarray(x, float) - np.mean(x)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), 1 / fs)
    band = (f >= lo) & (f <= hi)
    return float(f[band][np.argmax(spec[band])]) if band.any() else float("nan")


def motion_locked(ppg_clean: np.ndarray, fs_ppg: float, acc, fs_acc: float) -> bool:
    """True when the PPG's dominant rhythm is the wearer's movement (e.g. arm swing)."""
    if acc is None:
        return False
    acc = np.asarray(acc, float)
    mag = np.linalg.norm(acc, axis=1) if acc.ndim == 2 else acc
    if np.std(mag) < 0.05:
        return False
    f_acc = _dominant_freq(mag, fs_acc)
    f_ppg = _dominant_freq(ppg_clean, fs_ppg)
    return bool(np.isfinite(f_acc) and abs(f_acc - f_ppg) < 0.1)


def motion_penalty(activity: float) -> float:
    """Quality multiplier: 1 at rest, falling towards 0.3 with vigorous motion."""
    if not np.isfinite(activity):
        return 1.0
    return float(np.clip(1.0 - 2.5 * max(activity - 0.05, 0.0), 0.3, 1.0))


def extract_window_features(
    ecg: np.ndarray | None = None,
    fs_ecg: float | None = None,
    ppg: np.ndarray | None = None,
    fs_ppg: float | None = None,
    acc: np.ndarray | None = None,
    fs_acc: float | None = None,
    calibration: BPCalibration | None = None,
    extra: dict | None = None,
    return_details: bool = False,
):
    """Compute the engine features from raw waveforms.

    Any input can be omitted; features that depend on it become NaN.
    `extra` lets a device pass through values it measures directly
    (SpO2, skin temperature, EDA, respiratory rate).
    """
    rec: dict = {k: float("nan") for k in
                 ["heart_rate", "hrv_rmssd", "hrv_sdnn", "rhythm_irregularity",
                  "pat_ms", "sbp", "dbp", "pulse_rate", "perfusion_index"]}
    details: dict = {}
    qualities = []

    e = p = None
    if ecg is not None and fs_ecg:
        e = process_ecg(ecg, fs_ecg)
        details["ecg"] = e
        qualities.append(e.quality)
        if e.quality >= 0.4:
            rec.update(heart_rate=e.heart_rate, hrv_rmssd=e.hrv_rmssd,
                       hrv_sdnn=e.hrv_sdnn, rhythm_irregularity=e.rhythm_irregularity)

    if ppg is not None and fs_ppg:
        p = process_ppg(ppg, fs_ppg)
        details["ppg"] = p
        # Cross-checks that catch motion artefacts which look like clean pulses.
        if motion_locked(p.cleaned, fs_ppg, acc, fs_acc or fs_ppg):
            p.quality *= 0.3
            p.quality_detail["motion_locked"] = True
        if e is not None and e.quality >= 0.6 and np.isfinite(e.heart_rate) and \
                np.isfinite(p.pulse_rate) and abs(p.pulse_rate - e.heart_rate) > 0.1 * e.heart_rate:
            p.quality *= 0.3
            p.quality_detail["disagrees_with_ecg"] = True
        qualities.append(p.quality)
        if p.quality >= 0.4:
            rec["pulse_rate"] = p.pulse_rate
            rec["perfusion_index"] = p.perfusion_index
            # No ECG: fall back to pulse rate (HRV from PPG is less reliable,
            # so we only provide heart rate).
            if not np.isfinite(rec["heart_rate"]):
                rec["heart_rate"] = p.pulse_rate

    if e is not None and p is not None and e.quality >= 0.4 and p.quality >= 0.4:
        # Search window adapts to the beat interval so a pulse is never paired
        # with the following heartbeat. Absolute PAT differs between devices
        # (monitor filtering adds delay); only within-device changes matter.
        rr_med = float(np.median(e.rr_ms)) if len(e.rr_ms) else 800.0
        max_ms = float(np.clip(0.9 * rr_med, 300.0, 700.0))
        pats = pulse_arrival_times(e.r_peaks, p.feet, fs_ecg, fs_ppg, max_ms=max_ms)
        details["pat_series_ms"] = pats
        iqr = float(np.subtract(*np.percentile(pats, [75, 25]))) if len(pats) >= 5 else np.inf
        details["pat_iqr_ms"] = iqr
        if len(pats) >= 5 and iqr <= 30.0:
            rec["pat_ms"] = float(np.median(pats))
            if calibration is not None and calibration.n > 0:
                sbp, dbp = calibration.estimate([rec["pat_ms"]])
                rec["sbp"], rec["dbp"] = float(sbp[0]), float(dbp[0])

    act = activity_level(acc)
    rec["activity"] = act
    base_q = float(np.mean(qualities)) if qualities else float("nan")
    rec["signal_quality"] = base_q * motion_penalty(act) if np.isfinite(base_q) else float("nan")

    if extra:
        rec.update({k: float(v) for k, v in extra.items()})
    if return_details:
        return rec, details
    return rec

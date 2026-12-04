"""PPG processing: cleaning, pulse detection, pulse rate, perfusion, SpO2 and quality."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal, stats

from .filters import bandpass, fill_nans, lowpass


@dataclass
class PPGResult:
    fs: float
    cleaned: np.ndarray
    peaks: np.ndarray        # systolic peaks
    feet: np.ndarray         # pulse onsets (maximum upstroke slope)
    pulse_rate: float
    perfusion_index: float
    quality: float
    quality_detail: dict


def clean_ppg(ppg: np.ndarray, fs: float) -> np.ndarray:
    x = fill_nans(ppg)
    return bandpass(x, fs, 0.5, 8.0)


def detect_pulses(cleaned: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (systolic peaks, onset points).

    The onset fiducial is the point of maximum upstroke slope, which is more
    robust to noise than the trough itself and is the common choice for
    pulse arrival time measurements.
    """
    min_distance = int(0.3 * fs)
    prom = 0.3 * np.std(cleaned)
    peaks, _ = signal.find_peaks(cleaned, distance=min_distance, prominence=prom)
    slope = np.gradient(lowpass(cleaned, fs, 6.0))
    feet = []
    for p in peaks:
        lo = max(p - int(0.35 * fs), 0)
        if p - lo < 2:
            continue
        feet.append(lo + int(np.argmax(slope[lo:p])))
    return peaks, np.array(feet, dtype=int)


def ppg_quality(cleaned: np.ndarray, peaks: np.ndarray, fs: float) -> tuple[float, dict]:
    if len(peaks) < 4:
        return 0.0, {"skewness": 0.0, "template_corr": 0.0, "interval_cv": 1.0}
    # Skewness: clean PPG pulses are asymmetric (fast rise, slow fall).
    skew = float(stats.skew(cleaned))
    s_score = float(np.clip((skew + 0.2) / 0.8, 0, 1))

    # Template correlation over pulse windows.
    ibi = int(np.median(np.diff(peaks)))
    half = max(ibi // 2, 2)
    beats = np.array([cleaned[p - half: p + half] for p in peaks
                      if p - half >= 0 and p + half <= len(cleaned)])
    if len(beats) >= 3:
        template = np.median(beats, axis=0)
        corrs = [np.corrcoef(b, template)[0, 1] for b in beats]
        t_score = float(np.clip(np.nanmean(corrs), 0, 1))
    else:
        t_score = 0.0

    # Interval stability: motion creates spurious peaks with erratic spacing.
    intervals = np.diff(peaks) / fs
    cv = float(np.std(intervals) / np.mean(intervals))
    i_score = float(np.clip(1 - (cv - 0.1) / 0.3, 0, 1))

    q = float(np.clip(0.2 * s_score + 0.55 * t_score + 0.25 * i_score, 0, 1))
    if t_score < 0.6:
        q *= t_score / 0.6
    return q, {"skewness": round(skew, 2), "template_corr": round(t_score, 3),
               "interval_cv": round(cv, 3)}


def perfusion_index(raw: np.ndarray, fs: float) -> float:
    """AC/DC ratio in percent. Needs the raw (unfiltered) PPG with its DC level."""
    raw = fill_nans(raw)
    dc = float(np.mean(lowpass(raw, fs, 0.3)))
    if dc == 0:
        return float("nan")
    ac = np.percentile(bandpass(raw, fs, 0.5, 8.0), [5, 95])
    return float(100.0 * (ac[1] - ac[0]) / abs(dc))


def spo2_ratio_of_ratios(red: np.ndarray, ir: np.ndarray, fs: float,
                         a: float = 110.0, b: float = 25.0) -> float:
    """Classic two-wavelength SpO2 estimate: SpO2 = a - b * R.

    R = (AC_red / DC_red) / (AC_ir / DC_ir). The coefficients a, b are
    device-specific and must be calibrated against a reference oximeter;
    the defaults are the commonly quoted textbook values.
    """
    def ac_dc(x):
        x = fill_nans(x)
        dc = np.mean(lowpass(x, fs, 0.3))
        ac = np.std(bandpass(x, fs, 0.5, 8.0))
        return ac, dc
    ac_r, dc_r = ac_dc(red)
    ac_i, dc_i = ac_dc(ir)
    if dc_r == 0 or dc_i == 0 or ac_i == 0:
        return float("nan")
    r = (ac_r / dc_r) / (ac_i / dc_i)
    return float(np.clip(a - b * r, 50, 100))


def process_ppg(ppg: np.ndarray, fs: float) -> PPGResult:
    cleaned = clean_ppg(ppg, fs)
    peaks, feet = detect_pulses(cleaned, fs)
    if len(peaks) >= 3:
        ibi = np.diff(peaks) / fs
        ibi = ibi[(ibi > 0.27) & (ibi < 2.0)]
        pr = float(60.0 / np.median(ibi)) if len(ibi) else float("nan")
    else:
        pr = float("nan")
    q, detail = ppg_quality(cleaned, peaks, fs)
    return PPGResult(fs, cleaned, peaks, feet, pr, perfusion_index(ppg, fs), q, detail)

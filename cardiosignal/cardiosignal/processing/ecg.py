"""ECG processing: cleaning, R-peak detection, heart rate, HRV and signal quality.

R-peaks are found with a Pan-Tompkins style energy detector, then refined to
the true maximum of the band-passed ECG. Signal quality combines three
independent checks: QRS peakedness (kurtosis), beat-to-beat morphology
consistency, and physiological plausibility of the RR intervals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal, stats

from .filters import bandpass, fill_nans, moving_average


@dataclass
class ECGResult:
    fs: float
    cleaned: np.ndarray
    r_peaks: np.ndarray          # sample indices
    rr_ms: np.ndarray            # all RR intervals
    nn_ms: np.ndarray            # RR intervals after ectopic/artefact removal
    heart_rate: float
    hrv_rmssd: float
    hrv_sdnn: float
    rhythm_irregularity: float
    quality: float
    quality_detail: dict


def clean_ecg(ecg: np.ndarray, fs: float) -> np.ndarray:
    """Remove baseline wander (<0.5 Hz) and high-frequency noise (>40 Hz)."""
    x = fill_nans(ecg)
    x = bandpass(x, fs, 0.5, 40.0)
    # Notch out mains interference when the sampling rate allows it.
    for mains in (50.0, 60.0):
        if fs > 2.2 * mains:
            b, a = signal.iirnotch(mains, 30.0, fs)
            x = signal.filtfilt(b, a, x)
    return x


def detect_r_peaks(cleaned: np.ndarray, fs: float) -> np.ndarray:
    """Pan-Tompkins style detector. Handles either QRS polarity."""
    # Emphasise the steep QRS slopes.
    qrs_band = bandpass(cleaned, fs, 5.0, 15.0)
    deriv = np.gradient(qrs_band)
    energy = moving_average(deriv ** 2, int(0.12 * fs))

    min_distance = int(0.25 * fs)  # up to 240 bpm
    # Adaptive threshold: a fraction of a high percentile, robust to a few
    # large artefacts.
    thresh = 0.3 * np.percentile(energy, 98)
    candidates, _ = signal.find_peaks(energy, height=thresh, distance=min_distance)

    # Decide polarity once per segment: use whichever sign dominates the QRS.
    half = int(0.08 * fs)
    polarity = 1.0
    if len(candidates):
        pos = np.median([cleaned[max(c - half, 0): c + half].max() for c in candidates])
        neg = np.median([-cleaned[max(c - half, 0): c + half].min() for c in candidates])
        polarity = 1.0 if pos >= neg else -1.0

    refined = []
    for c in candidates:
        lo, hi = max(c - half, 0), min(c + half, len(cleaned))
        refined.append(lo + int(np.argmax(polarity * cleaned[lo:hi])))
    refined = np.unique(np.array(refined, dtype=int))

    # Remove peaks that are closer than the refractory period, keeping the larger.
    if len(refined) > 1:
        keep = [refined[0]]
        for p in refined[1:]:
            if p - keep[-1] < min_distance:
                if polarity * cleaned[p] > polarity * cleaned[keep[-1]]:
                    keep[-1] = p
            else:
                keep.append(p)
        refined = np.array(keep, dtype=int)
    return refined


def clean_rr(rr_ms: np.ndarray) -> np.ndarray:
    """Drop physiologically impossible intervals and ectopic-looking beats.

    A beat is treated as ectopic/artefact if it differs from the local median
    by more than 25%. This is the usual approach before computing HRV, which
    is meant to reflect autonomic regulation of normal-to-normal intervals.
    """
    rr = rr_ms[(rr_ms > 270) & (rr_ms < 2000)]
    if len(rr) < 5:
        return rr
    local = signal.medfilt(rr, kernel_size=5)
    return rr[np.abs(rr - local) <= 0.25 * local]


def _ectopic_mask(rr: np.ndarray) -> np.ndarray:
    """Mark premature beats followed by a compensatory pause.

    A premature (ectopic) beat gives a short interval followed by a long one
    whose sum is about two normal intervals. That short-long pair is a
    regular phenomenon of an otherwise regular rhythm, unlike the random
    intervals of atrial fibrillation, so it is excluded from irregularity.
    """
    mask = np.zeros(len(rr), dtype=bool)
    if len(rr) < 5:
        return mask
    local = signal.medfilt(rr, kernel_size=7 if len(rr) >= 7 else 5)
    for i in range(len(rr) - 1):
        ref = local[i]
        short = rr[i] < 0.88 * ref
        long_ = rr[i + 1] > 1.08 * ref
        compensates = abs(rr[i] + rr[i + 1] - 2 * ref) < 0.2 * ref
        if short and long_ and compensates:
            mask[i] = mask[i + 1] = True
    return mask


def irregularity_index(rr_ms: np.ndarray) -> float:
    """Fraction of successive RR changes larger than 8% of the local interval.

    Sinus rhythm at rest is typically 0.05-0.25 (breathing modulates the
    rate); atrial fibrillation is typically above 0.5 because each interval
    is essentially random. Premature beats with a compensatory pause are
    excluded first (see `_ectopic_mask`), since frequent ectopy is the main
    cause of false AF alarms with simple irregularity measures.
    """
    rr = rr_ms[(rr_ms > 270) & (rr_ms < 2000)]
    if len(rr) < 8:
        return float("nan")
    ect = _ectopic_mask(rr)
    d = np.abs(np.diff(rr)) / rr[:-1]
    # Ignore any change that touches an ectopic pair.
    touch = ect[:-1] | ect[1:]
    d = d[~touch]
    if len(d) < 6:
        # Mostly ectopic pairs (e.g. bigeminy): regular pattern, not random.
        return float(np.mean(touch == False))  # noqa: E712  -> near 0
    return float(np.mean(d > 0.08))


def hrv_metrics(nn_ms: np.ndarray) -> tuple[float, float]:
    if len(nn_ms) < 5:
        return float("nan"), float("nan")
    rmssd = float(np.sqrt(np.mean(np.diff(nn_ms) ** 2)))
    sdnn = float(np.std(nn_ms, ddof=1))
    return rmssd, sdnn


def ecg_quality(cleaned: np.ndarray, r_peaks: np.ndarray, fs: float, rr_ms: np.ndarray) -> tuple[float, dict]:
    """Return a 0-1 quality score and its components."""
    if len(r_peaks) < 4:
        return 0.0, {"kurtosis": 0.0, "template_corr": 0.0, "rr_plausible": 0.0}

    # 1. QRS peakedness: clean ECG is very spiky (kurtosis >> 3).
    kurt = float(stats.kurtosis(cleaned, fisher=False))
    k_score = float(np.clip((kurt - 3.0) / 5.0, 0, 1))

    # 2. Morphology consistency: correlation of each beat with the median beat.
    half = int(0.25 * fs)
    beats = np.array([cleaned[p - half: p + half] for p in r_peaks
                      if p - half >= 0 and p + half <= len(cleaned)])
    if len(beats) >= 3:
        template = np.median(beats, axis=0)
        corrs = [np.corrcoef(b, template)[0, 1] for b in beats]
        t_score = float(np.clip(np.nanmean(corrs), 0, 1))
    else:
        t_score = 0.0

    # 3. RR plausibility: fraction of intervals in 30-220 bpm range.
    plaus = float(np.mean((rr_ms > 270) & (rr_ms < 2000))) if len(rr_ms) else 0.0

    quality = float(np.clip(0.35 * k_score + 0.45 * t_score + 0.20 * plaus, 0, 1))
    # A very poor template correlation means the "beats" are probably noise.
    if t_score < 0.5:
        quality *= t_score / 0.5
    return quality, {"kurtosis": round(kurt, 2), "template_corr": round(t_score, 3),
                     "rr_plausible": round(plaus, 3)}


def process_ecg(ecg: np.ndarray, fs: float) -> ECGResult:
    cleaned = clean_ecg(ecg, fs)
    peaks = detect_r_peaks(cleaned, fs)
    rr = np.diff(peaks) / fs * 1000.0
    nn = clean_rr(rr)
    valid = rr[(rr > 270) & (rr < 2000)]
    # Mean of all plausible intervals: unbiased for irregular rhythms too.
    hr = float(60000.0 / np.mean(valid)) if len(valid) >= 3 else float("nan")
    rmssd, sdnn = hrv_metrics(nn)
    irr = irregularity_index(rr)
    q, detail = ecg_quality(cleaned, peaks, fs, rr)
    return ECGResult(fs, cleaned, peaks, rr, nn, hr, rmssd, sdnn, irr, q, detail)

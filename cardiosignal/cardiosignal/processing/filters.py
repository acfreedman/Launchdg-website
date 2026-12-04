"""Shared filtering helpers."""

from __future__ import annotations

import numpy as np
from scipy import signal


def bandpass(x: np.ndarray, fs: float, low: float, high: float, order: int = 3) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter."""
    x = np.asarray(x, dtype=float)
    nyq = fs / 2.0
    high = min(high, nyq * 0.95)
    sos = signal.butter(order, [low / nyq, high / nyq], btype="band", output="sos")
    padlen = min(len(x) - 1, 3 * (2 * order + 1) * 4)
    return signal.sosfiltfilt(sos, x, padlen=max(padlen, 0))


def lowpass(x: np.ndarray, fs: float, cutoff: float, order: int = 3) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    sos = signal.butter(order, cutoff / (fs / 2.0), btype="low", output="sos")
    return signal.sosfiltfilt(sos, x)


def moving_average(x: np.ndarray, width: int) -> np.ndarray:
    width = max(int(width), 1)
    return np.convolve(x, np.ones(width) / width, mode="same")


def fill_nans(x: np.ndarray) -> np.ndarray:
    """Linearly interpolate over NaN gaps so filters can run."""
    x = np.asarray(x, dtype=float).copy()
    bad = ~np.isfinite(x)
    if bad.all():
        return np.zeros_like(x)
    if bad.any():
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x

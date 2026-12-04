"""Synthetic data for developing and stress-testing CardioSignal.

Two generators:

* `simulate_waveforms` - seconds of ECG + PPG + accelerometer with a chosen
  rhythm, noise and motion, for testing the signal-processing layer.
* `simulate_person` - weeks of 5-minute feature records for one person with
  realistic circadian rhythms, activity, day-to-day variability, data gaps
  and poor-quality periods, plus an optional injected scenario with ground
  truth, for testing the baseline and anomaly layers.

Synthetic data is for engineering, not validation: it checks that the
software behaves as designed. Clinical performance must be evaluated on real
recordings (see `cardiosignal.io.physionet`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SCENARIOS = {
    "healthy": "No injected change (measures false alerts).",
    "illness_onset": "Temperature, heart rate and breathing up, HRV down for ~4 days.",
    "bp_rise": "Blood pressure climbs gradually (~1.2 mmHg/day systolic).",
    "af_episodes": "Intermittent episodes of an irregular, faster rhythm lasting 1-4 h.",
    "nocturnal_desaturation": "Repeated SpO₂ dips during sleep.",
    "stress": "Daytime electrodermal activity and heart rate up, HRV down at rest.",
    "motion_artifacts": "No physiological change, but much more motion and poor-quality data.",
}


# ----------------------------------------------------------------------
# Waveforms
# ----------------------------------------------------------------------
def _rr_series(duration_s: float, hr: float, rhythm: str, rng) -> np.ndarray:
    mean_rr = 60.0 / hr
    rrs, t = [], 0.0
    resp_f = 0.25
    while t < duration_s + 2:
        if rhythm == "af":
            rr = rng.uniform(0.55, 1.45) * mean_rr
        else:
            rr = mean_rr * (1 + 0.05 * np.sin(2 * np.pi * resp_f * t)) + rng.normal(0, 0.015)
            if rhythm == "ectopic" and rng.random() < 0.08 and rrs:
                rrs.append(0.6 * mean_rr)       # premature beat
                rr = 1.4 * mean_rr              # compensatory pause
        rrs.append(max(rr, 0.27))
        t += rrs[-1]
    return np.array(rrs)


def simulate_waveforms(duration_s: float = 60.0, fs: float = 250.0, hr: float = 65.0,
                       rhythm: str = "sinus", pat_ms: float = 250.0, noise: float = 0.03,
                       motion: float = 0.0, seed: int | None = 0) -> dict:
    """Return dict with ecg, ppg, acc (n,3), fs, beat times and true values.

    rhythm: "sinus", "af" or "ectopic". motion: 0 (still) to 1 (vigorous).
    """
    rng = np.random.default_rng(seed)
    n = int(duration_s * fs)
    t = np.arange(n) / fs
    rr = _rr_series(duration_s, hr, rhythm, rng)
    beats = np.cumsum(rr) - rr[0] + 0.3
    beats = beats[beats < duration_s + 1]

    ecg = np.zeros(n)
    ppg = np.zeros(n)
    for i, b in enumerate(beats):
        rr_i = rr[min(i, len(rr) - 1)]
        waves = [(-0.03, -0.12, 0.010), (0.0, 1.0, 0.011), (0.03, -0.22, 0.010),
                 (0.28 * np.sqrt(rr_i), 0.28, 0.045)]
        if rhythm != "af":
            waves.append((-0.18, 0.12, 0.022))
        for off, amp, w in waves:
            ecg += amp * np.exp(-0.5 * ((t - b - off) / w) ** 2)
        onset = b + pat_ms / 1000.0 + rng.normal(0, 0.003)
        amp = 1.0 if rhythm != "af" else rng.uniform(0.6, 1.1)
        rise = t - onset
        # Steepest upstroke (the PAT fiducial) is one SD before the systolic peak.
        ppg += amp * np.exp(-0.5 * ((rise - 0.055) / 0.055) ** 2) * (rise > -0.2)
        ppg += 0.45 * amp * np.exp(-0.5 * ((rise - 0.30) / 0.09) ** 2) * (rise > -0.2)
    if rhythm == "af":
        ecg += 0.04 * np.sin(2 * np.pi * 6.5 * t + rng.uniform(0, 6.28))

    # Baseline wander, sensor noise, mains interference.
    ecg += 0.1 * np.sin(2 * np.pi * 0.2 * t) + rng.normal(0, noise, n)
    ecg += 0.02 * np.sin(2 * np.pi * 60 * t)
    ppg += 0.15 * np.sin(2 * np.pi * 0.25 * t) + rng.normal(0, noise, n)

    # Motion: accelerometer bursts that corrupt the PPG strongly, ECG mildly.
    acc = np.tile([0.0, 0.0, 1.0], (n, 1)) + rng.normal(0, 0.01, (n, 3))
    if motion > 0:
        steps = np.sin(2 * np.pi * 1.8 * t)[:, None] * np.array([0.3, 0.2, 0.4]) * motion
        jitter = np.cumsum(rng.normal(0, 0.02 * motion, (n, 3)), axis=0)
        jitter -= np.linspace(0, 1, n)[:, None] * jitter[-1]
        acc += steps + jitter
        artefact = np.cumsum(rng.normal(0, 0.08 * motion, n))
        artefact -= np.linspace(0, artefact[-1], n)
        ppg += 1.5 * motion * np.sin(2 * np.pi * 1.8 * t + 0.5) + artefact
        ecg += 0.15 * motion * rng.normal(0, 1, n)

    ppg_raw = 100.0 + 2.0 * ppg  # DC level + pulsatile part (for perfusion index)
    return {"ecg": ecg, "ppg": ppg_raw, "acc": acc, "fs": fs, "t": t,
            "true_beats": beats, "true_hr": hr, "true_pat_ms": pat_ms, "rhythm": rhythm}


# ----------------------------------------------------------------------
# Multi-week feature records
# ----------------------------------------------------------------------
def simulate_person(days: int = 28, scenario: str = "healthy", onset_day: float = 18.0,
                    seed: int = 1, freq_min: int = 5, start: str = "2026-01-05") -> pd.DataFrame:
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {list(SCENARIOS)}")
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=int(days * 24 * 60 / freq_min), freq=f"{freq_min}min")
    n = len(idx)
    hour = idx.hour.values + idx.minute.values / 60.0
    day = (idx - idx[0]).total_seconds().values / 86400.0
    day_i = day.astype(int)

    # --- the person ---------------------------------------------------
    hr0 = rng.normal(64, 5)
    rmssd0 = float(np.clip(rng.normal(42, 10), 20, 80))
    sbp0, dbp0 = rng.normal(118, 6), rng.normal(76, 4)
    temp0 = rng.normal(33.4, 0.3)
    # Person-specific PAT-BP relation: SBP = a + b / PAT.
    b_true = rng.normal(30, 4)
    pat0 = 0.25
    a_true = sbp0 - b_true / pat0

    # Bedtime and wake time vary from night to night.
    bed = rng.normal(23.0, 0.6, days + 2)
    wake = rng.normal(7.0, 0.5, days + 2)
    h_from_noon = (hour - 12) % 24            # 0 at noon, 12 at midnight
    night_i = np.where(hour >= 12, day_i, day_i - 1) + 1
    asleep = (h_from_noon >= (bed[night_i] - 12)) & (h_from_noon < (wake[night_i] + 12))
    circ = np.cos(2 * np.pi * (hour - 15) / 24)   # +1 mid-afternoon, -1 at 3 am

    # Day-to-day variability (sleep, hydration, training load ...).
    d_hr = rng.normal(0, 1.8, days + 1)[day_i]
    d_rmssd = rng.normal(0, 0.08, days + 1)[day_i]
    d_temp = rng.normal(0, 0.12, days + 1)[day_i]
    d_bp = rng.normal(0, 2.5, days + 1)[day_i]

    # Activity: low at night, random bouts during the day.
    activity = np.where(asleep, 0.01, 0.025) + np.abs(rng.normal(0, 0.008, n))
    bouts = (~asleep) & (rng.random(n) < 0.06)
    bout_len = rng.integers(1, 8, n)
    for i in np.flatnonzero(bouts):
        activity[i:i + bout_len[i]] = rng.uniform(0.12, 0.45)
    active = activity > 0.08

    hr = hr0 + 6 * circ - 4 * asleep + d_hr + rng.normal(0, 2.0, n) + 40 * activity * active
    rmssd = rmssd0 * (1 - 0.15 * circ + 0.2 * asleep) * (1 + d_rmssd) * rng.lognormal(0, 0.12, n)
    rmssd = np.where(active, rmssd * 0.5, rmssd)
    sdnn = rmssd * 1.25 * rng.lognormal(0, 0.1, n)
    irr = np.clip(rng.normal(0.11, 0.035, n), 0.0, 1.0)
    spo2 = np.clip(rng.normal(97.2, 0.6, n) - 0.4 * asleep, 85, 100)
    temp = temp0 + 0.8 * asleep - 0.2 * circ + d_temp + rng.normal(0, 0.12, n) - 0.4 * active
    eda = np.clip(2.5 + 0.8 * circ - 1.2 * asleep + rng.lognormal(0, 0.25, n) - 1 + 2 * active, 0.2, None)
    resp = 14 + 0.8 * circ - 1.2 * asleep + rng.normal(0, 0.7, n) + 8 * activity * active
    sbp = sbp0 + 6 * circ - 10 * asleep + d_bp + rng.normal(0, 3, n) + 60 * activity * active
    dbp = dbp0 + 4 * circ - 7 * asleep + 0.6 * d_bp + rng.normal(0, 2, n) + 25 * activity * active

    truth = np.zeros(n, dtype=bool)
    after = day >= onset_day
    rng_s = np.random.default_rng(seed + 1000)

    if scenario == "illness_onset":
        ramp = np.clip((day - onset_day) / 1.0, 0, 1) * (day < onset_day + 4.5)
        temp += 0.9 * ramp
        hr += 10 * ramp
        rmssd *= 1 - 0.35 * ramp
        sdnn *= 1 - 0.3 * ramp
        resp += 3 * ramp
        spo2 -= 0.8 * ramp
        truth = ramp > 0.3
    elif scenario == "bp_rise":
        rise = np.clip(day - onset_day + 8, 0, None)   # starts 8 days before onset_day
        sbp += 1.2 * rise
        dbp += 0.7 * rise
        truth = rise >= 6  # >= ~7 mmHg systolic change
    elif scenario == "af_episodes":
        for d in range(int(onset_day), days):
            for _ in range(rng_s.integers(1, 3)):
                st = d + rng_s.uniform(0, 0.9)
                ln = rng_s.uniform(1, 4) / 24
                m = (day >= st) & (day < st + ln)
                truth |= m
        irr = np.where(truth, np.clip(rng.normal(0.72, 0.06, n), 0, 1), irr)
        hr = np.where(truth, hr + rng.normal(25, 5, n), hr)
        rmssd = np.where(truth, rmssd * 2.5, rmssd)
        sdnn = np.where(truth, sdnn * 2.2, sdnn)
    elif scenario == "nocturnal_desaturation":
        night = after & ((hour >= 1) & (hour < 5))
        dips = night & (rng.random(n) < 0.45)
        spo2 = np.where(dips, rng.uniform(86, 92, n), spo2)
        hr = np.where(dips, hr + 6, hr)
        truth = night
    elif scenario == "stress":
        m = after & (day < onset_day + 5) & (hour >= 8) & (hour < 20)
        eda += 3.0 * m
        hr += 9 * m
        rmssd = np.where(m, rmssd * 0.65, rmssd)
        sdnn = np.where(m, sdnn * 0.7, sdnn)
        sbp += 5 * m
        truth = m

    # PAT follows the (true) BP through the person-specific relation.
    pat_ms = 1000.0 * b_true / np.clip(sbp - a_true, 5, None) + rng.normal(0, 4, n)
    # The device reports calibrated cuffless BP estimates (with error).
    sbp_est = sbp + rng.normal(0, 4, n)
    dbp_est = dbp + rng.normal(0, 3, n)

    # Signal quality: worse with motion, occasional artefacts.
    quality = np.clip(rng.normal(0.88, 0.05, n) - 1.4 * activity, 0.05, 1.0)
    glitches = rng.random(n) < 0.01
    if scenario == "motion_artifacts":
        glitches |= after & (rng.random(n) < 0.25)
        activity = np.where(after & (rng.random(n) < 0.3), rng.uniform(0.1, 0.5, n), activity)
    quality = np.where(glitches, rng.uniform(0.05, 0.45, n), quality)
    # Artefacts corrupt the measured values too.
    for arr, sd in ((hr, 25), (rmssd, 40), (irr, 0.3), (spo2, 4), (pat_ms, 40)):
        arr[glitches] += rng.normal(0, sd, glitches.sum())

    df = pd.DataFrame({
        "timestamp": idx, "heart_rate": hr, "hrv_rmssd": np.clip(rmssd, 3, None),
        "hrv_sdnn": np.clip(sdnn, 4, None), "rhythm_irregularity": np.clip(irr, 0, 1),
        "spo2": np.clip(spo2, 70, 100), "skin_temp": temp, "eda": eda, "resp_rate": resp,
        "pat_ms": pat_ms, "sbp": sbp_est, "dbp": dbp_est,
        "activity": activity, "signal_quality": quality, "asleep": asleep,
        "truth_event": truth,
    })

    # Off-wrist (charging) ~1 h per day and random short gaps.
    charging = (hour >= 19) & (hour < 20)
    gaps = rng.random(n) < 0.02
    return df[~(charging | gaps)].reset_index(drop=True)

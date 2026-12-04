"""Cuffless blood-pressure *trend* estimation from pulse arrival time (PAT).

PAT is the delay from the ECG R-peak to the arrival of the pulse at the
wrist (PPG upstroke). When arterial pressure rises, arteries stiffen and the
pulse travels faster, so PAT falls. The relationship is person-specific and
drifts, which is why this module only produces a calibrated *trend*:

    SBP ~= a + b / PAT

`b` comes from a population prior unless the person has at least three
cuff readings paired with PAT, in which case both coefficients are fitted.
Without any cuff reading, only relative change is reported.

PAT includes the pre-ejection period, which changes with heart rate and
contractility independently of BP. That is a known limitation and one of
the reasons these estimates must be confirmed with a validated cuff.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Population prior for SBP = a + b / PAT(s). With PAT ~0.25 s this gives
# roughly -0.5 mmHg per +1 ms change, in line with published PAT-BP slopes.
PRIOR_B_SBP = 30.0     # mmHg * s
PRIOR_DBP_RATIO = 0.55  # DBP changes ~55% as much as SBP


def pulse_arrival_times(r_peaks: np.ndarray, ppg_feet: np.ndarray, fs_ecg: float,
                        fs_ppg: float, min_ms: float = 100, max_ms: float = 500) -> np.ndarray:
    """PAT in ms for every R-peak followed by a PPG onset within the window."""
    r_t = r_peaks / fs_ecg * 1000.0
    f_t = np.sort(ppg_feet / fs_ppg * 1000.0)
    pats = []
    for t in r_t:
        i = np.searchsorted(f_t, t + min_ms)
        if i < len(f_t) and f_t[i] - t <= max_ms:
            pats.append(f_t[i] - t)
    return np.array(pats)


@dataclass
class BPCalibration:
    """Per-person calibration from cuff readings."""
    pat_ms: list = field(default_factory=list)
    sbp: list = field(default_factory=list)
    dbp: list = field(default_factory=list)

    def add(self, pat_ms: float, sbp: float, dbp: float) -> None:
        self.pat_ms.append(float(pat_ms))
        self.sbp.append(float(sbp))
        self.dbp.append(float(dbp))

    @property
    def n(self) -> int:
        return len(self.pat_ms)

    def coefficients(self) -> dict | None:
        if self.n == 0:
            return None
        inv = 1.0 / (np.array(self.pat_ms) / 1000.0)
        sbp, dbp = np.array(self.sbp), np.array(self.dbp)
        if self.n >= 3 and np.ptp(inv) > 0.05:
            b_s, a_s = np.polyfit(inv, sbp, 1)
            b_d, a_d = np.polyfit(inv, dbp, 1)
            # Guard against nonsensical (negative) fitted slopes.
            if b_s <= 0:
                b_s = PRIOR_B_SBP
                a_s = float(np.mean(sbp - b_s * inv))
            if b_d <= 0:
                b_d = PRIOR_B_SBP * PRIOR_DBP_RATIO
                a_d = float(np.mean(dbp - b_d * inv))
            method = "fitted"
        else:
            b_s, b_d = PRIOR_B_SBP, PRIOR_B_SBP * PRIOR_DBP_RATIO
            a_s = float(np.mean(sbp - b_s * inv))
            a_d = float(np.mean(dbp - b_d * inv))
            method = "single-point + population slope"
        return {"a_sbp": float(a_s), "b_sbp": float(b_s),
                "a_dbp": float(a_d), "b_dbp": float(b_d), "method": method}

    def estimate(self, pat_ms) -> tuple[np.ndarray, np.ndarray]:
        pat_ms = np.asarray(pat_ms, dtype=float)
        c = self.coefficients()
        if c is None:
            nan = np.full_like(pat_ms, np.nan)
            return nan, nan
        inv = 1.0 / (pat_ms / 1000.0)
        return c["a_sbp"] + c["b_sbp"] * inv, c["a_dbp"] + c["b_dbp"] * inv


def bp_trend(daily: "np.ndarray", days: "np.ndarray", min_days: int = 5) -> dict:
    """Linear trend of daily mean BP: slope (mmHg/day), 95% CI and total change."""
    from scipy import stats

    daily = np.asarray(daily, dtype=float)
    days = np.asarray(days, dtype=float)
    ok = np.isfinite(daily)
    if ok.sum() < min_days:
        return {"slope_per_day": float("nan"), "ci95": (float("nan"), float("nan")),
                "change": float("nan"), "p_value": float("nan"), "n_days": int(ok.sum())}
    res = stats.linregress(days[ok], daily[ok])
    t = stats.t.ppf(0.975, ok.sum() - 2)
    ci = (res.slope - t * res.stderr, res.slope + t * res.stderr)
    span = days[ok].max() - days[ok].min()
    return {"slope_per_day": float(res.slope), "ci95": (float(ci[0]), float(ci[1])),
            "change": float(res.slope * span), "p_value": float(res.pvalue),
            "n_days": int(ok.sum())}

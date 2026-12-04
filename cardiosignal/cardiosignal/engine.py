"""CardioSignal engine: baseline + anomaly scoring + multisignal analysis.

Input is a table of time-stamped feature records (one row per window, for
example every 5 minutes), as produced by `processing.extract_window_features`
or imported from a wearable (see `cardiosignal.io`). Missing features are
fine: they are simply not scored.

For each record the engine computes:

* a robust, personal z-score per feature against the baseline for that time of day;
* per-feature *evidence*: how far the feature is beyond its normal range in
  the concerning direction, smoothed over time so that sustained changes
  count more than single outliers;
* the **experimental physiological anomaly score** (0-100), which combines
  the evidence across signals and rewards agreement between independent
  signals;
* an uncertainty band for that score (Monte Carlo over baseline
  uncertainty and measurement noise, which grows with poor signal quality
  and an immature baseline);
* matched multisignal patterns with plain-language explanations.

The score is NOT a probability of disease.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .baseline import BaselineModel
from .config import EngineConfig
from .patterns import PATTERN_BY_ID, match_patterns
from .processing.bp import bp_trend

SCORE_SCALE = 4.0  # evidence units that map to ~63/100


@dataclass
class AnalysisResult:
    records: pd.DataFrame
    alerts: list[dict]
    trends: dict
    summary: dict
    config: EngineConfig = field(repr=False, default=None)


def _score_from_evidence(total: np.ndarray) -> np.ndarray:
    return 100.0 * (1.0 - np.exp(-np.maximum(total, 0.0) / SCORE_SCALE))


def infer_sleep(hour: float, activity: float) -> bool:
    """Fallback when the device does not report sleep: very still, at night-ish hours."""
    night = hour >= 21 or hour < 10
    return bool(night and np.isfinite(activity) and activity < 0.018)


class CardioSignalEngine:
    def __init__(self, config: EngineConfig | None = None):
        self.config = config or EngineConfig()
        self.baseline = BaselineModel(self.config)
        self.rng = np.random.default_rng(self.config.random_seed)
        d = self.config.uncertainty_draws
        names = list(self.config.features)
        # Draw 0 is the noise-free estimate; draws 1..d sample uncertainty.
        self._ev = {n: np.zeros(d + 1) for n in names}
        self._zs = {n: 0.0 for n in names}     # smoothed signed z (for patterns)
        self._alpha = 0.5 ** (1.0 / max(self.config.evidence_halflife, 1e-6))

    # ------------------------------------------------------------------
    def _evidence(self, zd: np.ndarray) -> np.ndarray:
        """Convert directional z (>=0) to evidence. Below ~2 SD contributes nothing."""
        s = self.config.sensitivity
        return np.maximum(zd * s - 2.0, 0.0)

    def process_record(self, row: dict) -> dict:
        cfg = self.config
        ts = pd.Timestamp(row["timestamp"])
        t = ts.timestamp()
        hour = ts.hour + ts.minute / 60.0
        quality = row.get("signal_quality", np.nan)
        quality = 1.0 if not np.isfinite(quality) else float(quality)
        activity = row.get("activity", np.nan)
        at_rest = (not np.isfinite(activity)) or activity < cfg.rest_activity_threshold
        asleep = row.get("asleep", np.nan)
        if asleep is None or (isinstance(asleep, float) and not np.isfinite(asleep)):
            asleep = infer_sleep(hour, activity)
        asleep = bool(asleep)
        quality_ok = quality >= cfg.min_quality
        maturity = self.baseline.maturity()
        d = cfg.uncertainty_draws

        out: dict = {"timestamp": ts, "at_rest": at_rest, "asleep": asleep, "signal_quality": quality,
                     "quality_ok": quality_ok, "maturity": maturity}
        accepted: dict[str, float] = {}
        n_scored = 0
        abs_flags: list[str] = []
        raw_values = {}

        for name, spec in cfg.features.items():
            x = row.get(name, np.nan)
            x = float(x) if x is not None and np.isfinite(x) else np.nan
            raw_values[name] = x
            ref = self.baseline.reference(spec, hour, asleep)
            out[f"base_{name}"] = ref.median
            out[f"scale_{name}"] = ref.scale
            out[f"src_{name}"] = ref.source

            scorable = np.isfinite(x) and quality_ok and (at_rest or not spec.rest_only)
            if not scorable:
                out[f"z_{name}"] = np.nan
                self._ev[name] *= self._alpha
                self._zs[name] *= self._alpha
                continue

            n_scored += 1
            z = (x - ref.median) / ref.scale
            out[f"z_{name}"] = z

            # Monte Carlo: uncertain baseline centre + measurement noise that
            # grows as signal quality falls.
            noise_sd = spec.scale_floor * (0.5 + 2.0 * (1.0 - quality))
            med_draws = ref.median + self.rng.normal(0, ref.median_se, d)
            x_draws = x + self.rng.normal(0, noise_sd, d)
            z_all = np.concatenate([[z], (x_draws - med_draws) / ref.scale])
            if spec.direction == "up":
                zd = np.maximum(z_all, 0)
            elif spec.direction == "down":
                zd = np.maximum(-z_all, 0)
            else:
                zd = np.abs(z_all)

            ev = self._evidence(zd)
            # Shrink evidence while the personal baseline is still immature
            # (population priors are a weak reference for one individual).
            if ref.source == "population":
                ev *= 0.25
            else:
                ev *= 0.4 + 0.6 * maturity

            # Absolute safety limits apply regardless of baseline.
            if (spec.abs_low is not None and x < spec.abs_low) or \
               (spec.abs_high is not None and x > spec.abs_high):
                if quality >= 0.7 and (at_rest or not spec.rest_only):
                    abs_flags.append(name)
                    ev = np.maximum(ev, 3.0)

            self._ev[name] = self._alpha * self._ev[name] + (1 - self._alpha) * ev * spec.weight
            self._zs[name] = self._alpha * self._zs[name] + (1 - self._alpha) * z

            if abs(z) < cfg.baseline_exclusion_z and name not in abs_flags:
                accepted[name] = x

        # Baseline learns only from good-quality data; rest-only features
        # only from rest periods (handled by `scorable` above).
        if accepted:
            self.baseline.observe(t, hour, accepted, asleep)
        else:
            self.baseline.tick(t)

        # --- multisignal combination --------------------------------------
        ev_matrix = np.vstack([self._ev[n] for n in cfg.features])  # (features, draws)
        active = ev_matrix > 0.5
        n_active = active.sum(axis=0)
        # Agreement between independent signals is stronger evidence than
        # one signal alone (one sensor can be wrong; several rarely agree by chance).
        coherence = 1.0 + 0.3 * np.maximum(n_active - 1, 0)
        total = ev_matrix.sum(axis=0) * coherence
        scores = _score_from_evidence(total)

        out["score"] = float(scores[0])
        out["score_lo"] = float(np.percentile(scores[1:], 10))
        out["score_hi"] = float(np.percentile(scores[1:], 90))
        width = out["score_hi"] - out["score_lo"]
        out["confidence"] = "high" if width < 15 else ("moderate" if width < 30 else "low")
        out["n_signals_scored"] = n_scored
        out["abs_flags"] = ",".join(abs_flags)
        for name in cfg.features:
            out[f"ev_{name}"] = float(self._ev[name][0])
            out[f"zs_{name}"] = float(self._zs[name])

        pats = match_patterns(self._zs, raw_values) if out["score"] >= cfg.watch_threshold * 0.6 else []
        out["patterns"] = ",".join(p.id for p in pats)

        if out["score"] >= cfg.review_threshold or (abs_flags and out["score"] >= cfg.watch_threshold):
            level = "review"
        elif out["score"] >= cfg.watch_threshold:
            level = "watch"
        else:
            level = "normal"
        if maturity < 0.5 and not abs_flags and level != "normal":
            level = "learning"   # baseline still forming; shown but not alerted
        if n_scored == 0:
            level = "insufficient data"
        out["level"] = level
        return out

    # ------------------------------------------------------------------
    def run(self, data: pd.DataFrame) -> AnalysisResult:
        df = data.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)
        rows = df.to_dict("records")
        out = pd.DataFrame([self.process_record(r) for r in rows])
        # Keep the original measurements alongside the engine output.
        for col in df.columns:
            if col not in out.columns:
                out[col] = df[col].values
        alerts = summarise_alerts(out)
        trends = daily_trends(out, self.config)
        alerts += [trend_alert(t) for t in trends["alerts"]]
        alerts.sort(key=lambda a: a["start"])
        summary = build_summary(out, alerts, trends, self.config)
        return AnalysisResult(out, alerts, trends, summary, self.config)


# ----------------------------------------------------------------------
def summarise_alerts(rec: pd.DataFrame, merge_gap: str = "3h") -> list[dict]:
    """Group consecutive elevated records into episodes."""
    elevated = rec[rec["level"].isin(["watch", "review"])]
    if elevated.empty:
        return []
    gap = pd.Timedelta(merge_gap)
    episodes = []
    start_idx = prev_idx = elevated.index[0]
    for idx in list(elevated.index[1:]) + [None]:
        if idx is not None and rec.at[idx, "timestamp"] - rec.at[prev_idx, "timestamp"] <= gap:
            prev_idx = idx
            continue
        seg = rec.loc[start_idx:prev_idx]
        seg_el = seg[seg["level"].isin(["watch", "review"])]
        pats: dict[str, int] = {}
        for p in seg_el["patterns"]:
            for pid in filter(None, p.split(",")):
                pats[pid] = pats.get(pid, 0) + 1
        top_signals = (seg_el[[c for c in seg.columns if c.startswith("ev_")]]
                       .mean().sort_values(ascending=False))
        top_signals = [c[3:] for c, v in top_signals.items() if v > 0.3][:3]
        episodes.append({
            "kind": "episode",
            "start": seg["timestamp"].iloc[0],
            "end": seg["timestamp"].iloc[-1],
            "duration_h": round((seg["timestamp"].iloc[-1] - seg["timestamp"].iloc[0])
                                .total_seconds() / 3600 + 5 / 60, 2),
            "peak_score": round(float(seg["score"].max()), 1),
            "level": "review" if (seg["level"] == "review").any() else "watch",
            "patterns": [pid for pid, _ in sorted(pats.items(), key=lambda kv: -kv[1])],
            "pattern_titles": [PATTERN_BY_ID[pid].title for pid, _ in
                               sorted(pats.items(), key=lambda kv: -kv[1])],
            "top_signals": top_signals,
        })
        if idx is not None:
            start_idx = prev_idx = idx
    return episodes


def trend_alert(t: dict) -> dict:
    pid = "bp_elevation" if t["feature"] in ("sbp", "dbp") else None
    return {
        "kind": "trend", "start": t["start"], "end": t["end"],
        "duration_h": round((t["end"] - t["start"]).total_seconds() / 3600, 1),
        "peak_score": float("nan"), "level": "review",
        "patterns": [pid] if pid else [],
        "pattern_titles": [f"Sustained upward trend: {t['label']}" if TREND_FEATURES[t["feature"]][0] > 0
                           else f"Sustained downward trend: {t['label']}"],
        "top_signals": [t["feature"]],
    }


TREND_FEATURES = {
    # feature: (meaningful change over the window, label)
    "sbp": (8.0, "Systolic BP"),
    "dbp": (5.0, "Diastolic BP"),
    "heart_rate": (6.0, "Resting heart rate"),
    "hrv_rmssd": (-8.0, "HRV (RMSSD)"),
    "spo2": (-1.5, "SpO₂"),
}


def _trend_findings(daily: pd.DataFrame, cols: list[str]) -> dict:
    findings = {}
    days = (daily.index - daily.index[0]).days.values.astype(float)
    for col in cols:
        meaningful, label = TREND_FEATURES[col]
        tr = bp_trend(daily[col].values, days)
        if not np.isfinite(tr["slope_per_day"]):
            continue
        lo, hi = tr["ci95"]
        significant = (lo > 0 or hi < 0)
        big = (tr["change"] >= meaningful) if meaningful > 0 else (tr["change"] <= meaningful)
        tr["label"] = label
        tr["flag"] = bool(significant and big)
        findings[col] = tr
    return findings


def daily_trends(rec: pd.DataFrame, config: EngineConfig, window_days: int = 14,
                 min_days: int = 7) -> dict:
    """Day-level trend analysis on good-quality resting, awake data.

    Short-term anomaly scoring catches changes over hours to days; this
    catches slow drifts over weeks (the classic example being a gradual rise
    in blood pressure). The analysis is re-run as of each day, so it reports
    when a drift first became detectable, not only whether it exists now.
    """
    mask = rec["quality_ok"] & rec["at_rest"]
    if "asleep" in rec:
        mask &= ~rec["asleep"].astype(bool)
    good = rec[mask].copy()
    if good.empty:
        return {"daily": pd.DataFrame(), "findings": {}, "alerts": []}
    good["date"] = good["timestamp"].dt.floor("D")
    cols = [c for c in TREND_FEATURES if c in good.columns and good[c].notna().any()]
    daily = good.groupby("date")[cols].mean()

    alerts, first_flag = [], {}
    for i in range(min_days, len(daily) + 1):
        window = daily.iloc[max(0, i - window_days):i]
        for col, tr in _trend_findings(window, cols).items():
            if tr["flag"] and col not in first_flag:
                first_flag[col] = window.index[-1]
    for col, day in first_flag.items():
        alerts.append({
            "kind": "trend", "start": day, "end": daily.index[-1] + pd.Timedelta(hours=23, minutes=59),
            "feature": col, "label": TREND_FEATURES[col][1],
        })
    findings = _trend_findings(daily.iloc[-window_days:], cols) if len(daily) >= min_days else {}
    return {"daily": daily, "findings": findings, "alerts": alerts}


def build_summary(rec: pd.DataFrame, alerts: list[dict], trends: dict, config: EngineConfig) -> dict:
    latest = rec.iloc[-1]
    scored = rec[rec["n_signals_scored"] > 0]
    days = (rec["timestamp"].iloc[-1] - rec["timestamp"].iloc[0]).total_seconds() / 86400
    return {
        "days_of_data": round(days, 1),
        "records": int(len(rec)),
        "pct_scored": round(100 * len(scored) / max(len(rec), 1), 1),
        "pct_good_quality": round(100 * rec["quality_ok"].mean(), 1),
        "latest_score": round(float(latest["score"]), 1),
        "latest_range": (round(float(latest["score_lo"]), 1), round(float(latest["score_hi"]), 1)),
        "latest_level": latest["level"],
        "latest_confidence": latest["confidence"],
        "baseline_maturity": round(float(latest["maturity"]), 2),
        "n_alert_episodes": len(alerts),
        "n_review_episodes": sum(a["level"] == "review" for a in alerts),
        "trend_flags": [v["label"] for v in trends.get("findings", {}).values() if v.get("flag")],
    }


def analyze(data: pd.DataFrame, config: EngineConfig | None = None) -> AnalysisResult:
    """Convenience wrapper: run a fresh engine over a feature table."""
    return CardioSignalEngine(config).run(data)

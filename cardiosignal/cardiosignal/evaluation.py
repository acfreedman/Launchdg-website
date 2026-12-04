"""Scenario-based evaluation of the engine on simulated data.

Metrics per scenario:
* detected - fraction of runs where an alert episode overlapped the true event;
* hours_to_detect - median delay from event start to first overlapping alert;
* false_episodes_per_week - alert episodes that did not overlap any true event,
  counted after the warm-up period;
* pattern_match - fraction of detected runs where the expected pattern was named.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import EngineConfig
from .engine import analyze
from .simulate import SCENARIOS, simulate_person

EXPECTED_PATTERN = {
    "illness_onset": "systemic_strain",
    "bp_rise": "bp_elevation",
    "af_episodes": "rhythm_irregularity",
    "nocturnal_desaturation": "oxygenation_drop",
    "stress": "sympathetic_activation",
}


def evaluate_run(data: pd.DataFrame, result, warmup_days: float) -> dict:
    rec = result.records
    truth = data.set_index("timestamp")["truth_event"].reindex(rec["timestamp"]).fillna(False)
    # Alerts that trail the event by up to 2 h (smoothing) belong to that event.
    tol = pd.Series(truth.values.astype(float), index=rec["timestamp"].values)
    truth_tol = (tol.rolling("2h").max() > 0).values
    truth = truth.values
    t0 = rec["timestamp"].iloc[0] + pd.Timedelta(days=warmup_days)
    true_eps = rec.loc[truth, "timestamp"]
    detected, delay, false_eps, pattern_hit = False, np.nan, 0, False
    for a in result.alerts:
        if a["end"] < t0:
            continue
        m = (rec["timestamp"] >= a["start"]) & (rec["timestamp"] <= a["end"])
        if truth_tol[m.values].any():
            if not detected:
                delay = (a["start"] - true_eps.iloc[0]).total_seconds() / 3600
            detected = True
            pattern_hit |= any(p in a["patterns"] for p in EXPECTED_PATTERN.values())
        else:
            false_eps += 1
    weeks = (rec["timestamp"].iloc[-1] - t0).total_seconds() / (7 * 86400)
    return {"has_event": bool(truth.any()), "detected": detected, "hours_to_detect": delay,
            "false_per_week": false_eps / max(weeks, 1e-9), "pattern_hit": pattern_hit}


def evaluate_scenarios(seeds=range(5), days: int = 28, config: EngineConfig | None = None,
                       scenarios=None) -> pd.DataFrame:
    config = config or EngineConfig()
    rows = []
    for sc in scenarios or SCENARIOS:
        runs = []
        for s in seeds:
            data = simulate_person(days=days, scenario=sc, seed=int(s))
            res = analyze(data, config)
            r = evaluate_run(data, res, config.warmup_days)
            if sc in EXPECTED_PATTERN:
                exp = EXPECTED_PATTERN[sc]
                r["pattern_hit"] = any(exp in a["patterns"] for a in res.alerts)
            runs.append(r)
        df = pd.DataFrame(runs)
        has = df["has_event"].any()
        rows.append({
            "scenario": sc,
            "runs": len(df),
            "detected": f"{df['detected'].mean():.0%}" if has else "-",
            "hours_to_detect": round(float(np.nanmedian(df["hours_to_detect"])), 1)
            if has and df["detected"].any() else np.nan,
            "false_episodes_per_week": round(float(df["false_per_week"].mean()), 2),
            "expected_pattern_named": f"{df['pattern_hit'].mean():.0%}" if sc in EXPECTED_PATTERN else "-",
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Real-data check: rhythm irregularity vs expert labels (MIT-BIH AF Database)
# ----------------------------------------------------------------------
def validate_afdb(records=None, segments_per_class: int = 2, segment_s: float = 300.0,
                  window_s: float = 60.0, threshold: float = 0.4, seed: int = 0,
                  progress=None) -> dict:
    """Window-level AF detection on real ECG using the irregularity index.

    For each record, sample up to `segments_per_class` stretches of atrial
    fibrillation and of other rhythms (from the expert annotations), split
    them into windows, and compare the irregularity index with the label.
    Windows with poor signal quality are reported separately, not dropped
    silently.
    """
    import wfdb
    from sklearn.metrics import roc_auc_score

    from .io.physionet import PRESETS, afdb_rhythm, load, to_feature_records

    rng = np.random.default_rng(seed)
    records = records or PRESETS["afdb"]["example_records"]
    rows = []
    for k, rec in enumerate(records):
        if progress:
            progress(k, len(records), rec)
        path = f"physionet://{PRESETS['afdb']['db']}/{rec}"
        try:
            hdr = wfdb.rdheader(path)
            rhythm = afdb_rhythm(path, hdr.sig_len, hdr.fs)
        except Exception as exc:  # network or missing annotation
            rows.append({"record": rec, "error": str(exc)})
            continue
        rhythm = rhythm[(rhythm["end_s"] - rhythm["start_s"]) >= segment_s]
        for is_af in (True, False):
            pool = rhythm[(rhythm["rhythm"] == "AFIB") == is_af]
            if pool.empty:
                continue
            picks = pool.sample(min(segments_per_class, len(pool)), random_state=int(rng.integers(1e9)))
            for _, iv in picks.iterrows():
                st = rng.uniform(iv["start_s"], iv["end_s"] - segment_s)
                r = load("afdb", rec, st, segment_s)
                f = to_feature_records(r, window_s)
                f["record"] = rec
                f["label_af"] = f["reference_rhythm"] == "AFIB"
                rows.append(f)
    feats = pd.concat([r for r in rows if isinstance(r, pd.DataFrame)], ignore_index=True)
    good = feats[(feats["signal_quality"] >= 0.5) & feats["rhythm_irregularity"].notna()]
    y, s = good["label_af"].values, good["rhythm_irregularity"].values
    pred = s > threshold
    tp, fn = int((pred & y).sum()), int((~pred & y).sum())
    tn, fp = int((~pred & ~y).sum()), int((pred & ~y).sum())
    return {
        "windows_total": int(len(feats)),
        "windows_good_quality": int(len(good)),
        "records": int(good["record"].nunique()),
        "af_windows": int(y.sum()), "non_af_windows": int((~y).sum()),
        "threshold": threshold,
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "auc": float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan"),
        "windows": feats,
    }

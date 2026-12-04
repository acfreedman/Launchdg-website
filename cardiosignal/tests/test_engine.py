import numpy as np
import pandas as pd
import pytest

from cardiosignal import EngineConfig, analyze
from cardiosignal.baseline import BaselineModel
from cardiosignal.config import FEATURES
from cardiosignal.evaluation import evaluate_run
from cardiosignal.simulate import simulate_person


@pytest.fixture(scope="module")
def runs():
    out = {}
    for sc in ("healthy", "illness_onset", "af_episodes", "nocturnal_desaturation", "bp_rise", "motion_artifacts"):
        d = simulate_person(days=24, scenario=sc, onset_day=15, seed=11)
        out[sc] = (d, analyze(d))
    return out


def test_output_shape(runs):
    _, res = runs["healthy"]
    r = res.records
    for col in ("score", "score_lo", "score_hi", "level", "confidence", "patterns"):
        assert col in r
    assert r["score"].between(0, 100).all()
    assert (r["score_lo"] <= r["score_hi"] + 1e-9).all()


def test_healthy_person_has_few_alerts(runs):
    d, res = runs["healthy"]
    m = evaluate_run(d, res, EngineConfig().warmup_days)
    assert m["false_per_week"] <= 0.5


def test_motion_artifacts_do_not_cause_alerts(runs):
    d, res = runs["motion_artifacts"]
    assert evaluate_run(d, res, EngineConfig().warmup_days)["false_per_week"] <= 0.5


@pytest.mark.parametrize("scenario,pattern", [
    ("illness_onset", "systemic_strain"),
    ("af_episodes", "rhythm_irregularity"),
    ("nocturnal_desaturation", "oxygenation_drop"),
    ("bp_rise", "bp_elevation"),
])
def test_events_detected_with_expected_pattern(runs, scenario, pattern):
    d, res = runs[scenario]
    m = evaluate_run(d, res, EngineConfig().warmup_days)
    assert m["detected"]
    assert any(pattern in a["patterns"] for a in res.alerts)


def test_bp_rise_flagged_by_trend(runs):
    _, res = runs["bp_rise"]
    assert res.trends["findings"]["sbp"]["flag"]
    _, healthy = runs["healthy"]
    assert not healthy.trends["findings"]["sbp"]["flag"]


def test_sensitivity_changes_scores(runs):
    d, base = runs["illness_onset"]
    hi = analyze(d, EngineConfig(sensitivity=1.4))
    assert hi.records["score"].mean() > base.records["score"].mean()


def test_missing_signals_are_tolerated():
    d = simulate_person(days=10, seed=3)[["timestamp", "heart_rate", "spo2"]]
    res = analyze(d)
    assert res.records["n_signals_scored"].max() <= 2
    assert res.records["z_hrv_rmssd"].isna().all()


def test_baseline_excludes_recent_data_until_lag():
    m = BaselineModel(EngineConfig(min_bucket_samples=2), lag_hours=24)
    t0 = pd.Timestamp("2026-01-01 10:00").timestamp()
    for i in range(10):
        m.observe(t0 + i * 300, 10.0, {"heart_rate": 60.0})
    assert m.reference(FEATURES["heart_rate"], 10.0).source == "population"
    m.tick(t0 + 25 * 3600)
    ref = m.reference(FEATURES["heart_rate"], 10.0)
    assert ref.source == "bucket" and ref.median == 60.0
    assert ref.scale == FEATURES["heart_rate"].scale_floor


def test_absolute_limit_flags_even_without_baseline():
    ts = pd.date_range("2026-01-01", periods=12, freq="5min")
    d = pd.DataFrame({"timestamp": ts, "spo2": [85.0] * 12, "signal_quality": 0.95, "activity": 0.01})
    res = analyze(d)
    assert "spo2" in res.records["abs_flags"].iloc[-1]
    assert res.records["level"].iloc[-1] in ("watch", "review")

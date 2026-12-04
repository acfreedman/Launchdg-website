import numpy as np
import pytest

from cardiosignal.processing import BPCalibration, extract_window_features, process_ecg, process_ppg
from cardiosignal.processing.ecg import irregularity_index
from cardiosignal.simulate import simulate_waveforms


@pytest.mark.parametrize("hr", [45, 70, 120, 160])
def test_ecg_heart_rate_and_peaks(hr):
    w = simulate_waveforms(60, 250, hr=hr, seed=2)
    e = process_ecg(w["ecg"], 250)
    assert abs(e.heart_rate - hr) < 0.05 * hr
    # Nearly every true beat inside the record is detected.
    inside = w["true_beats"][(w["true_beats"] > 0.2) & (w["true_beats"] < 59.8)]
    assert abs(len(e.r_peaks) - len(inside)) <= 2
    assert e.quality > 0.8


def test_ppg_pulse_rate_matches():
    w = simulate_waveforms(60, 250, hr=75, seed=4)
    p = process_ppg(w["ppg"], 250)
    assert abs(p.pulse_rate - 75) < 3
    assert p.quality > 0.8


def test_af_is_more_irregular_than_sinus_and_ectopy():
    irr = {r: process_ecg(simulate_waveforms(60, 250, hr=80, rhythm=r, seed=5)["ecg"], 250).rhythm_irregularity
           for r in ("sinus", "ectopic", "af")}
    assert irr["af"] > 0.5
    assert irr["sinus"] < 0.3
    assert irr["ectopic"] < 0.3   # premature beats with compensatory pause are discounted


def test_irregularity_needs_enough_beats():
    assert np.isnan(irregularity_index(np.array([800, 810, 790.0])))


def test_pulse_arrival_time_tracks_truth():
    pats = []
    for true in (200, 260, 320):
        w = simulate_waveforms(60, 250, hr=70, pat_ms=true, seed=6)
        pats.append(extract_window_features(w["ecg"], 250, w["ppg"], 250, w["acc"], 250)["pat_ms"])
    assert all(np.isfinite(pats))
    # Ordering and step size are preserved (absolute offset may differ by device).
    assert np.allclose(np.diff(pats), 60, atol=8)


def test_motion_lowers_quality_and_suppresses_ppg_features():
    still = simulate_waveforms(60, 250, hr=70, motion=0.0, seed=7)
    moving = simulate_waveforms(60, 250, hr=70, motion=0.8, seed=7)
    f_still = extract_window_features(still["ecg"], 250, still["ppg"], 250, still["acc"], 250)
    f_move = extract_window_features(moving["ecg"], 250, moving["ppg"], 250, moving["acc"], 250)
    assert f_still["signal_quality"] > 0.8
    assert f_move["signal_quality"] < 0.5
    assert np.isnan(f_move["pat_ms"])


def test_bp_calibration():
    cal = BPCalibration()
    assert np.isnan(cal.estimate([250])[0][0])
    cal.add(250, 120, 80)
    sbp, dbp = cal.estimate([250, 230])
    assert sbp[0] == pytest.approx(120)
    assert sbp[1] > sbp[0] and dbp[1] > dbp[0]   # shorter PAT -> higher BP
    for pat, s, d in ((220, 132, 86), (280, 112, 74)):
        cal.add(pat, s, d)
    assert cal.coefficients()["method"] == "fitted"

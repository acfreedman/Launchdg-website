"""CardioSignal v0.1 monitoring dashboard.

Run from the cardiosignal/ folder:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from cardiosignal import __version__  # noqa: E402
from cardiosignal.config import FEATURES, EngineConfig  # noqa: E402
from cardiosignal.engine import TREND_FEATURES, analyze  # noqa: E402
from cardiosignal.io.wearables import FEATURE_CSV_HELP, load_apple_health, load_feature_csv  # noqa: E402
from cardiosignal.patterns import PATTERN_BY_ID, SAFETY_NOTE  # noqa: E402
from cardiosignal.processing import extract_window_features  # noqa: E402
from cardiosignal.simulate import SCENARIOS, simulate_person, simulate_waveforms  # noqa: E402

# Palette (validated reference palette; status colours reserved for status).
BLUE, BLUE_LIGHT, BLUE_BAND = "#257de0", "#84b9f3", "rgba(37,125,224,0.15)"
ORANGE = "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
GOOD, WARNING, SERIOUS, CRITICAL = "#0aac23", "#fbb315", "#f18a59", "#dc3c3d"
NEUTRAL_BAND = "rgba(102,102,102,0.12)"
LEVEL_STYLE = {
    "normal": ("✔", "Normal", GOOD),
    "watch": ("▲", "Watch", WARNING),
    "review": ("◆", "Review", CRITICAL),
    "learning": ("…", "Learning baseline", INK2),
    "insufficient data": ("–", "Insufficient data", INK2),
}

st.set_page_config(page_title="CardioSignal v0.1", layout="wide")


def style(fig: go.Figure, height: int = 320, title: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40 if title else 10, b=10),
        title=dict(text=title, font=dict(size=14, color=INK)) if title else None,
        plot_bgcolor="white", paper_bgcolor="white", font=dict(color=INK2, size=12),
        hovermode="x unified", legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"),
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


# ----------------------------------------------------------------------
# Data loading (cached)
# ----------------------------------------------------------------------
@st.cache_data(show_spinner="Running CardioSignal...")
def run_engine(data: pd.DataFrame, sensitivity: float, baseline_days: float, warmup_days: float):
    cfg = EngineConfig(sensitivity=sensitivity, baseline_days=baseline_days, warmup_days=warmup_days)
    res = analyze(data, cfg)
    return res.records, res.alerts, res.trends, res.summary


@st.cache_data
def sim_data(days, scenario, onset, seed):
    return simulate_person(days=days, scenario=scenario, onset_day=onset, seed=seed)


@st.cache_data(show_spinner="Streaming recording from PhysioNet...")
def physionet_features(preset, record, start_s, duration_s, window_s):
    from cardiosignal.io.physionet import load, to_feature_records
    rec = load(preset, record, start_s, duration_s)
    return to_feature_records(rec, window_s)


@st.cache_data(show_spinner="Streaming recording from PhysioNet...")
def physionet_raw(preset, record, start_s, duration_s):
    from cardiosignal.io.physionet import load
    return load(preset, record, start_s, duration_s)


# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
st.sidebar.title("CardioSignal")
st.sidebar.caption(f"v{__version__} · research prototype")
source = st.sidebar.radio("Data source", ["Simulated person", "Upload feature CSV",
                                          "Upload Apple Health export"])
data, truth_note = None, None
if source == "Simulated person":
    scenario = st.sidebar.selectbox("Scenario", list(SCENARIOS), index=1,
                                    format_func=lambda s: s.replace("_", " ").capitalize())
    st.sidebar.caption(SCENARIOS[scenario])
    days = st.sidebar.slider("Days of data", 10, 60, 28)
    onset = st.sidebar.slider("Event starts on day", 6, max(days - 2, 7), min(18, days - 3))
    seed = st.sidebar.number_input("Person (random seed)", 0, 999, 1)
    data = sim_data(days, scenario, float(onset), int(seed))
    truth_note = "Shaded grey: when the simulated event was actually present (ground truth)."
elif source == "Upload feature CSV":
    st.sidebar.caption(FEATURE_CSV_HELP)
    f = st.sidebar.file_uploader("Feature CSV", type=["csv"])
    if f is not None:
        try:
            data = load_feature_csv(f)
        except ValueError as e:
            st.sidebar.error(str(e))
    sample = sim_data(21, "illness_onset", 14.0, 3).drop(columns=["truth_event"])
    st.sidebar.download_button("Download a sample CSV", sample.to_csv(index=False),
                               "cardiosignal_sample.csv", "text/csv")
else:
    st.sidebar.caption("iPhone Health app → profile → Export All Health Data. "
                       "Unzip and upload export.xml. Processed in memory only.")
    f = st.sidebar.file_uploader("export.xml", type=["xml"])
    since = st.sidebar.date_input("Only data since", pd.Timestamp.today() - pd.Timedelta(days=60))
    if f is not None:
        try:
            data = load_apple_health(f, since=str(since))
        except Exception as e:  # noqa: BLE001
            st.sidebar.error(f"Could not read export: {e}")

st.sidebar.divider()
st.sidebar.subheader("Engine settings")
sensitivity = st.sidebar.slider("Sensitivity", 0.6, 1.6, 1.0, 0.05,
                                help=">1 flags smaller changes (more alerts); <1 is more conservative.")
baseline_days = st.sidebar.slider("Baseline memory (days)", 7, 30, 14)
warmup_days = st.sidebar.slider("Warm-up before alerts (days)", 2, 10, 5)

# ----------------------------------------------------------------------
st.title("CardioSignal v0.1")
st.warning("**Experimental physiological anomaly score - not a diagnosis.** " + SAFETY_NOTE, icon="⚠️")

tabs = st.tabs(["Monitor", "Signals", "Blood pressure", "Data quality", "Waveform lab", "Validation"])

if data is None:
    for t in tabs[:4]:
        t.info("Choose or upload data in the sidebar.")
    rec = None
else:
    rec, alerts, trends, summary = run_engine(data, sensitivity, float(baseline_days), float(warmup_days))
    if "truth_event" in data:
        rec["truth_event"] = data.set_index("timestamp")["truth_event"].reindex(rec["timestamp"]).values


def truth_spans(rec: pd.DataFrame):
    if "truth_event" not in rec or not rec["truth_event"].fillna(False).any():
        return []
    t = rec["truth_event"].fillna(False).astype(bool).values
    ts = rec["timestamp"].values
    spans, start = [], None
    for i, v in enumerate(t):
        if v and start is None:
            start = ts[i]
        if start is not None and (not v or i == len(t) - 1):
            spans.append((start, ts[i]))
            start = None
    return spans


# ----------------------------------------------------------------------
# Monitor
# ----------------------------------------------------------------------
if rec is not None:
    with tabs[0]:
        icon, label, color = LEVEL_STYLE.get(summary["latest_level"], LEVEL_STYLE["normal"])
        c = st.columns(5)
        c[0].metric("Latest anomaly score", f"{summary['latest_score']:.0f} / 100",
                    help="Experimental physiological anomaly score. 0 = matches personal baseline.")
        c[0].caption(f"Likely range {summary['latest_range'][0]:.0f}-{summary['latest_range'][1]:.0f} "
                     f"· {summary['latest_confidence']} confidence")
        c[1].markdown(f"**Status**<br><span style='font-size:1.6rem;color:{color}'>{icon}</span> "
                      f"<span style='font-size:1.3rem'>{label}</span>", unsafe_allow_html=True)
        c[2].metric("Baseline maturity", f"{summary['baseline_maturity']:.0%}")
        c[2].caption(f"{summary['days_of_data']} days of data")
        c[3].metric("Good-quality data", f"{summary['pct_good_quality']:.0f}%")
        c[4].metric("Alert episodes", summary["n_alert_episodes"])
        c[4].caption(f"{summary['n_review_episodes']} needing review")

        fig = go.Figure()
        for a, b in truth_spans(rec):
            fig.add_vrect(x0=a, x1=b, fillcolor=NEUTRAL_BAND, line_width=0, layer="below")
        fig.add_trace(go.Scatter(x=rec["timestamp"], y=rec["score_hi"], line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=rec["timestamp"], y=rec["score_lo"], fill="tonexty",
                                 fillcolor=BLUE_BAND, line=dict(width=0), name="Uncertainty (10-90%)",
                                 hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=rec["timestamp"], y=rec["score"], line=dict(color=BLUE, width=2),
                                 name="Anomaly score", customdata=rec[["level", "patterns"]],
                                 hovertemplate="%{y:.0f} · %{customdata[0]}<br>%{customdata[1]}<extra></extra>"))
        cfg = EngineConfig()
        for thr, name, col in ((cfg.watch_threshold, "Watch", WARNING), (cfg.review_threshold, "Review", CRITICAL)):
            fig.add_hline(y=thr, line=dict(color=col, width=1, dash="dot"),
                          annotation_text=name, annotation_font_color=INK2, annotation_position="top left")
        fig.update_yaxes(range=[0, 100], title="Score")
        st.plotly_chart(style(fig, 360, "Experimental physiological anomaly score"), width="stretch")
        if truth_note:
            st.caption(truth_note)

        left, right = st.columns([3, 2])
        with left:
            st.subheader("Alert episodes")
            if not alerts:
                st.success("No alert episodes. Physiology has stayed within this person's usual range.")
            for a in reversed(alerts[-12:]):
                ic, lab, col = LEVEL_STYLE[a["level"]]
                when = f"{a['start']:%a %d %b %H:%M}"
                kind = "trend" if a.get("kind") == "trend" else f"{a['duration_h']:.1f} h, peak score {a['peak_score']:.0f}"
                titles = ", ".join(a["pattern_titles"]) or "Unusual combination of signals"
                with st.expander(f"{ic} {lab} · {when} · {titles} ({kind})"):
                    sig = ", ".join(FEATURES[s].label for s in a["top_signals"] if s in FEATURES)
                    st.markdown(f"**Main contributing signals:** {sig or 'n/a'}")
                    for pid in a["patterns"]:
                        p = PATTERN_BY_ID.get(pid)
                        if p:
                            st.markdown(f"**{p.title}.** {p.description}\n\n*Suggested follow-up:* {p.follow_up}")
        with right:
            st.subheader("Multi-week trends")
            f = trends.get("findings", {})
            if not f:
                st.info("Trends need at least 7 days of resting data.")
            else:
                rows = [{"Signal": v["label"], "Change over window": f"{v['change']:+.1f}",
                         "Per day": f"{v['slope_per_day']:+.2f}",
                         "Status": "▲ Sustained change" if v["flag"] else "✔ Stable"}
                        for v in f.values()]
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.subheader("What drives the score now")
            last = rec.iloc[-1]
            ev = {FEATURES[k].label: last[f"ev_{k}"] for k in FEATURES if f"ev_{k}" in rec}
            ev = pd.Series(ev).sort_values()
            ev = ev[ev > 0.05]
            if ev.empty:
                st.caption("No signal is currently outside its usual range.")
            else:
                fb = go.Figure(go.Bar(x=ev.values, y=ev.index, orientation="h", marker_color=BLUE,
                                      hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
                fb.update_xaxes(title="Evidence (smoothed)")
                st.plotly_chart(style(fb, 60 + 28 * len(ev)), width="stretch")

    # ------------------------------------------------------------------
    # Signals
    # ------------------------------------------------------------------
    with tabs[1]:
        available = [k for k in FEATURES if k in rec and rec[k].notna().any()]
        default = [k for k in ["heart_rate", "hrv_rmssd", "skin_temp", "spo2", "rhythm_irregularity", "sbp"]
                   if k in available]
        chosen = st.multiselect("Signals", available, default=default,
                                format_func=lambda k: f"{FEATURES[k].label} ({FEATURES[k].unit})")
        st.caption("Dots: measured values that were scored (good quality; resting where required). "
                   "Line and band: this person's learned baseline for that time of day and sleep state "
                   "(median ± 2 robust SD). Red: more than 2.5 SD from baseline in the concerning direction. "
                   "Isolated red points are expected by chance; the score responds to sustained, multi-signal changes.")
        spans = truth_spans(rec)
        for k in chosen:
            spec = FEATURES[k]
            scored = rec[rec[f"z_{k}"].notna()]
            if scored.empty:
                continue
            z = scored[f"z_{k}"]
            bad = (z > 2.5) if spec.direction == "up" else (z < -2.5) if spec.direction == "down" else (z.abs() > 2.5)
            fig = go.Figure()
            for a, b in spans:
                fig.add_vrect(x0=a, x1=b, fillcolor=NEUTRAL_BAND, line_width=0, layer="below")
            pers = scored[scored[f"src_{k}"] != "population"]
            fig.add_trace(go.Scatter(x=pers["timestamp"], y=pers[f"base_{k}"] + 2 * pers[f"scale_{k}"],
                                     line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=pers["timestamp"], y=pers[f"base_{k}"] - 2 * pers[f"scale_{k}"],
                                     fill="tonexty", fillcolor=BLUE_BAND, line=dict(width=0),
                                     name="Personal range", hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=pers["timestamp"], y=pers[f"base_{k}"], line=dict(color=BLUE, width=1.5),
                                     name="Baseline", hovertemplate="baseline %{y:.1f}<extra></extra>"))
            fig.add_trace(go.Scattergl(x=scored.loc[~bad, "timestamp"], y=scored.loc[~bad, k], mode="markers",
                                       marker=dict(size=4, color=INK2, opacity=0.45), name="Measured",
                                       hovertemplate="%{y:.1f}<extra></extra>"))
            fig.add_trace(go.Scattergl(x=scored.loc[bad, "timestamp"], y=scored.loc[bad, k], mode="markers",
                                       marker=dict(size=6, color=CRITICAL, line=dict(color="white", width=1)),
                                       name="Outside usual range", hovertemplate="%{y:.1f} (unusual)<extra></extra>"))
            fig.update_yaxes(title=spec.unit)
            st.plotly_chart(style(fig, 260, spec.label), width="stretch")

    # ------------------------------------------------------------------
    # Blood pressure
    # ------------------------------------------------------------------
    with tabs[2]:
        st.markdown(
            "Cuffless estimates come from **pulse arrival time** (ECG R-peak to wrist pulse). "
            "They need calibration against a validated cuff and are reported as **trends**. "
            "Daily values below use good-quality, resting, awake data only.")
        daily = trends.get("daily", pd.DataFrame())
        if daily.empty or "sbp" not in daily or daily["sbp"].notna().sum() < 3:
            st.info("Not enough blood-pressure data. Needs ECG + PPG (pulse arrival time) with cuff "
                    "calibration, or cuff readings imported from the wearable app.")
        else:
            fig = go.Figure()
            for col, name, colr in (("sbp", "Systolic", BLUE), ("dbp", "Diastolic", ORANGE)):
                d = daily[col].dropna()
                fig.add_trace(go.Scatter(x=d.index, y=d.values, mode="lines+markers", name=name,
                                         line=dict(color=colr, width=2), marker=dict(size=8),
                                         hovertemplate=f"{name} %{{y:.0f}} mmHg<extra></extra>"))
                tr = trends["findings"].get(col)
                if tr and np.isfinite(tr["slope_per_day"]):
                    recent = d.iloc[-14:]
                    x = (recent.index - recent.index[0]).days.values
                    fit = np.polyval(np.polyfit(x, recent.values, 1), x)
                    fig.add_trace(go.Scatter(x=recent.index, y=fit, mode="lines", line=dict(color=colr, width=1, dash="dash"),
                                             name=f"{name} 14-day trend", hoverinfo="skip"))
            fig.update_yaxes(title="mmHg (estimated)")
            st.plotly_chart(style(fig, 380, "Daily resting blood pressure estimate"), width="stretch")
            rows = []
            for col in ("sbp", "dbp"):
                tr = trends["findings"].get(col)
                if tr:
                    rows.append({"": tr["label"], "Change (14 d)": f"{tr['change']:+.1f} mmHg",
                                 "Slope": f"{tr['slope_per_day']:+.2f} mmHg/day",
                                 "95% CI": f"{tr['ci95'][0]:+.2f} to {tr['ci95'][1]:+.2f}",
                                 "Assessment": "▲ Sustained rise - confirm with cuff" if tr["flag"] else "✔ No sustained rise"})
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    # ------------------------------------------------------------------
    # Data quality
    # ------------------------------------------------------------------
    with tabs[3]:
        c = st.columns(3)
        c[0].metric("Records", f"{summary['records']:,}")
        c[1].metric("Scored", f"{summary['pct_scored']:.0f}%")
        c[2].metric("Good quality", f"{summary['pct_good_quality']:.0f}%")
        q = rec.set_index("timestamp")["signal_quality"].resample("1h").mean()
        fig = go.Figure(go.Scatter(x=q.index, y=q.values, line=dict(color=BLUE, width=2), name="Quality",
                                   hovertemplate="%{y:.2f}<extra></extra>"))
        fig.add_hline(y=EngineConfig().min_quality, line=dict(color=INK2, dash="dot", width=1),
                      annotation_text="Minimum for scoring", annotation_font_color=INK2)
        fig.update_yaxes(range=[0, 1], title="Mean quality (hourly)")
        st.plotly_chart(style(fig, 280, "Signal quality"), width="stretch")
        cov = pd.Series({FEATURES[k].label: rec[f"z_{k}"].notna().mean() * 100 for k in FEATURES
                         if f"z_{k}" in rec}).sort_values()
        fig = go.Figure(go.Bar(x=cov.values, y=cov.index, orientation="h", marker_color=BLUE,
                               text=[f"{v:.0f}%" for v in cov.values], textposition="outside",
                               hovertemplate="%{y}: %{x:.0f}% of records scored<extra></extra>"))
        fig.update_xaxes(range=[0, 110], title="% of records scored")
        st.plotly_chart(style(fig, 60 + 26 * len(cov), "Coverage by signal"), width="stretch")
        st.caption("Rest-only signals (heart rate, HRV, EDA, BP) are not scored during activity; "
                   "any signal is skipped when quality is below the minimum.")

# ----------------------------------------------------------------------
# Waveform lab
# ----------------------------------------------------------------------
with tabs[4]:
    st.markdown("Feed raw ECG + PPG through the signal-processing layer and inspect what it detects.")
    wsrc = st.radio("Waveform source", ["Synthetic", "PhysioNet: Pulse Transit Time PPG (wearable-like)",
                                        "PhysioNet: BIDMC (ICU)", "PhysioNet: MIT-BIH AF database"],
                    horizontal=True)
    ecg = ppg = acc = None
    fs = 250.0
    if wsrc == "Synthetic":
        c = st.columns(5)
        rhythm = c[0].selectbox("Rhythm", ["sinus", "af", "ectopic"])
        hr = c[1].slider("Heart rate", 40, 160, 68)
        pat = c[2].slider("Pulse arrival time (ms)", 150, 400, 250)
        motion = c[3].slider("Motion", 0.0, 1.0, 0.0, 0.1)
        noise = c[4].slider("Sensor noise", 0.0, 0.3, 0.03, 0.01)
        w = simulate_waveforms(30, fs, hr, rhythm, pat, noise, motion, seed=1)
        ecg, ppg, acc = w["ecg"], w["ppg"], w["acc"]
    else:
        from cardiosignal.io.physionet import PRESETS
        preset = "ptt" if "Transit" in wsrc else ("bidmc" if "BIDMC" in wsrc else "afdb")
        c = st.columns(3)
        record = c[0].selectbox("Record", PRESETS[preset]["example_records"])
        start = c[1].number_input("Start (s)", 0, 30000, 0, 30)
        dur = c[2].slider("Duration (s)", 10, 60, 30)
        try:
            r = physionet_raw(preset, record, float(start), float(dur))
            ecg, ppg, acc, fs = r.ecg, r.ppg, r.acc, r.fs
            if r.rhythm is not None:
                from cardiosignal.io.physionet import rhythm_at
                st.caption(f"Expert rhythm label for this segment: **{rhythm_at(r.rhythm, start, start + dur)}**")
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not load from PhysioNet: {e}")

    if ecg is not None or ppg is not None:
        feats, det = extract_window_features(ecg, fs if ecg is not None else None, ppg,
                                             fs if ppg is not None else None, acc, fs, return_details=True)
        t = np.arange(len(ecg if ecg is not None else ppg)) / fs
        rows = 2 if (ecg is not None and ppg is not None) else 1
        fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                            subplot_titles=[s for s, x in (("ECG (cleaned) with detected R-peaks", ecg),
                                                           ("PPG (cleaned) with detected pulse onsets", ppg))
                                            if x is not None])
        row = 1
        if ecg is not None:
            e = det["ecg"]
            fig.add_trace(go.Scattergl(x=t, y=e.cleaned, line=dict(color=INK2, width=1), name="ECG"), row=row, col=1)
            fig.add_trace(go.Scattergl(x=e.r_peaks / fs, y=e.cleaned[e.r_peaks], mode="markers",
                                       marker=dict(color=BLUE, size=8), name="R-peak"), row=row, col=1)
            row += 1
        if ppg is not None:
            p = det["ppg"]
            fig.add_trace(go.Scattergl(x=t, y=p.cleaned, line=dict(color=INK2, width=1), name="PPG"), row=row, col=1)
            fig.add_trace(go.Scattergl(x=p.feet / fs, y=p.cleaned[p.feet], mode="markers",
                                       marker=dict(color=ORANGE, size=8), name="Pulse onset"), row=row, col=1)
        fig.update_xaxes(title="seconds", row=rows, col=1)
        st.plotly_chart(style(fig, 230 * rows + 40), width="stretch")

        c1, c2 = st.columns(2)
        show = {FEATURES[k].label if k in FEATURES else k: v for k, v in feats.items()
                if isinstance(v, float) and np.isfinite(v)}
        c1.dataframe(pd.DataFrame({"Feature": list(show), "Value": [f"{v:.2f}" for v in show.values()]}),
                     hide_index=True, width="stretch")
        qd = {}
        if "ecg" in det:
            qd.update({f"ECG {k}": v for k, v in det["ecg"].quality_detail.items()})
            qd["ECG quality"] = round(det["ecg"].quality, 3)
        if "ppg" in det:
            qd.update({f"PPG {k}": v for k, v in det["ppg"].quality_detail.items()})
            qd["PPG quality"] = round(det["ppg"].quality, 3)
        c2.dataframe(pd.DataFrame({"Quality check": list(qd), "Result": [str(v) for v in qd.values()]}),
                     hide_index=True, width="stretch")

# ----------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------
with tabs[5]:
    st.subheader("Simulated scenarios")
    st.markdown("Each scenario is run on several simulated people. This checks that the engine behaves as "
                "designed; it is **not** clinical validation.")
    n = st.slider("People per scenario", 1, 10, 3)
    if st.button("Run scenario evaluation"):
        from cardiosignal.evaluation import evaluate_scenarios
        with st.spinner("Running..."):
            st.dataframe(evaluate_scenarios(seeds=range(n), config=EngineConfig(sensitivity=sensitivity)),
                         hide_index=True, width="stretch")
    st.subheader("Real ECG: irregular rhythm vs expert labels")
    st.markdown("Streams labelled segments from the MIT-BIH Atrial Fibrillation Database (22 records) and "
                "checks the rhythm-irregularity index window by window. Takes a few minutes.")
    if st.button("Run AF validation"):
        from cardiosignal.evaluation import validate_afdb
        bar = st.progress(0.0)
        res = validate_afdb(progress=lambda k, n, r: bar.progress((k + 1) / n, text=f"Record {r}"))
        res.pop("windows")
        st.json({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()})

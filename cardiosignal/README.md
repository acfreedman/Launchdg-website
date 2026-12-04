# CardioSignal v0.1

A research prototype that learns a person's normal cardiovascular patterns, monitors continuously, and flags
unusual **combinations** of physiological signals.

> **Output: an *experimental physiological anomaly score* (0-100), not a diagnosis and not a probability of
> disease.** CardioSignal cannot detect a heart attack. Anyone with chest pain, shortness of breath, fainting
> or other worrying symptoms should contact emergency services regardless of what this tool shows.

## Architecture

```
Wearable / dataset ──► Signal processing ──► Baseline engine ──► Anomaly engine ──► Multisignal analysis ──► Dashboard / API
 ECG PPG ACC            clean, detect beats,   personal median/MAD   robust z-scores,     score + uncertainty,      trends, quality,
 SpO2 temp EDA BP       quality, motion        per time-of-day and   direction-aware      explainable patterns,     alerts, follow-up
 (or Apple Health)      checks, PAT → BP       sleep/wake context    evidence, absolute   multi-week trends
                                                                     safety limits
```

| Module | What it does |
|---|---|
| `cardiosignal/processing/ecg.py` | Band-pass + mains notch, Pan-Tompkins R-peak detection, HR, HRV (RMSSD, SDNN), rhythm-irregularity index that discounts premature beats, ECG quality (kurtosis, beat-template correlation, RR plausibility) |
| `cardiosignal/processing/ppg.py` | PPG cleaning, pulse peaks and onsets, pulse rate, perfusion index, two-wavelength SpO₂ (ratio of ratios), PPG quality |
| `cardiosignal/processing/window.py` | One 30-120 s window of ECG/PPG/accelerometer → one feature record. Rejects PPG locked to the wearer's movement or disagreeing with ECG |
| `cardiosignal/processing/bp.py` | Pulse arrival time (PAT); cuff-calibrated cuffless BP **trend** (SBP ≈ a + b/PAT); linear trend test with 95% CI |
| `cardiosignal/baseline.py` | Personal baseline: robust stats, 14-day memory, separate time-of-day × sleep/wake contexts, 24 h lag and exclusion of abnormal values so a developing problem is not learned as "normal" |
| `cardiosignal/engine.py` | Per-signal evidence, smoothing, multisignal score (agreement between independent signals raises it), Monte Carlo uncertainty band, alert levels, episode grouping, multi-week trends |
| `cardiosignal/patterns.py` | Plain-language, non-diagnostic patterns (irregular rhythm, oxygenation drop, raised temperature + HR/HRV change, stress-like activation, BP above baseline, resting tachy/bradycardia) with proportionate follow-up suggestions |
| `cardiosignal/io/` | Apple Health `export.xml` importer, generic CSV importer, PhysioNet streaming loaders |
| `cardiosignal/simulate.py` | Synthetic ECG/PPG waveforms and multi-week wearable data with injectable scenarios and ground truth |
| `cardiosignal/evaluation.py` | Scenario evaluation and real-ECG AF validation |
| `dashboard/app.py` | Streamlit monitoring dashboard |
| `api/main.py` | FastAPI service for devices and the future app |

## Quick start

```bash
cd cardiosignal
pip install -r requirements.txt
streamlit run dashboard/app.py          # dashboard at http://localhost:8501
uvicorn api.main:app --reload           # API docs at http://localhost:8000/docs
pytest -q                               # 25 tests
python scripts/evaluate.py --seeds 5    # simulated-scenario evaluation
python scripts/validate_afdb.py         # real-ECG AF check (streams from PhysioNet, a few minutes)
```

The dashboard accepts a simulated person, a feature CSV (download a sample from the sidebar) or an Apple Health
export. Its **Waveform lab** tab runs raw ECG/PPG through the processing layer, including real recordings streamed
from PhysioNet.

## Results so far

**Real ECG - MIT-BIH Atrial Fibrillation Database** (22 records, 324 one-minute windows with expert labels):

| | |
|---|---|
| AF windows detected (sensitivity) | 100% |
| Non-AF windows correctly not flagged (specificity) | 87% |
| AUC | 0.96 |

Most false positives are non-AF rhythms with frequent ectopic beats. Discounting premature beats with a
compensatory pause raised specificity from 82% to 87%. These are window-level results from a Holter dataset,
not a wrist wearable.

**Simulated scenarios** (5 synthetic people each, 28 days, alerts counted after a 5-day warm-up):

| Scenario | Detected | Expected pattern named | False alert episodes / week |
|---|---|---|---|
| Healthy (no event) | - | - | 0.00 |
| Illness onset | 100% (median 6 h) | 100% | 0.00 |
| Gradual BP rise | 100% | 100% | 0.12 |
| AF episodes | 100% | 100% | 0.00 |
| Nocturnal desaturation | 100% | 100% | 0.00 |
| Stress | 100% | 100% | 0.00 |
| Motion artefacts only | - | - | 0.00 |

Synthetic data only shows that the software behaves as designed. It says nothing about clinical performance.

**Real wearable-style recordings** (PhysioNet Pulse Transit Time PPG): at rest, ECG heart rate and PPG pulse rate
agree to within about 1 bpm and PAT is stable. During walking and running, quality drops and PPG-derived
values are withheld instead of reported wrongly.

## Data sources

| Source | Used for | Access |
|---|---|---|
| [Pulse Transit Time PPG](https://physionet.org/content/pulse-transit-time-ppg/1.1.0/) | Wearable-like ECG + PPG + motion | Open, streamed |
| [BIDMC PPG and Respiration](https://physionet.org/content/bidmc/1.0.0/) | ICU ECG + PPG | Open, streamed |
| [MIT-BIH AF Database](https://physionet.org/content/afdb/1.0.0/) | Rhythm validation with expert labels | Open, streamed |
| [PTB-XL](https://physionet.org/content/ptb-xl/) | 21,801 labelled 12-lead ECGs - next step for ECG morphology | Open, download |
| [MIMIC-IV Waveform](https://physionet.org/content/mimic4wdb/) | Long continuous ICU waveforms incl. arterial BP - PAT/BP work | Credentialed (PhysioNet account + DUA) |
| Apple Health export | Real-world data from an existing wearable | User's own data |

Hospital data differs from everyday wearable data: sensors are better placed, patients are sicker and mostly
still, and devices add their own delays. For example, BIDMC PAT is about 550 ms against about 110 ms in the
PTT dataset. CardioSignal therefore compares each person only with themselves, and only within one device.

## Wearable strategy

Phase 1 uses existing wearables to prove the algorithm. Apple Watch exports give heart rate, HRV (SDNN), SpO₂,
sleeping wrist temperature, respiratory rate and sleep, which feed the baseline and anomaly engine directly. They
do **not** give raw ECG/PPG waveforms or continuous BP, so PAT-based BP and per-beat rhythm analysis need a device
with raw-signal access (research wearables such as Polar H10 + Verity Sense, Empatica EmbracePlus, or a dev kit)
or, later, custom hardware. The engine scores whatever signals are present, so each device can be added without
changing the core.

## Regulatory note

Software that analyses physiological signals to flag possible medical conditions, especially with time-critical
alerts, can be regulated as a medical device (in the US, Software as a Medical Device under FDA oversight;
FDA's general-wellness and clinical-decision-support guidance sets the boundaries). v0.1 is a research tool:
it uses non-diagnostic language, says when it is uncertain, and always points to standard care. Before any
use by the public, get regulatory advice on intended use and classification.

## Known limitations / next steps

- PAT-based BP needs per-person cuff calibration and drifts. Validate on MIMIC-IV with arterial-line BP.
- The irregularity index flags any irregular rhythm, not only AF. Next: PTB-XL morphology features and a learned classifier.
- Patterns are hand-written rules. Next: learn signal interactions from labelled real-world data while keeping explanations.
- Thresholds are tuned on synthetic data. They need calibration on real longitudinal wearable data.
- The API is stateless. A production service would keep a persistent engine per person.

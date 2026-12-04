"""Feature definitions and engine settings for CardioSignal.

Every signal the engine understands is described once here: its unit, which
direction of change matters, how small a change is still meaningful (the
noise floor), and any absolute limits that are flagged no matter what the
person's baseline is.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    label: str
    unit: str
    # "up", "down" or "both": which direction of deviation counts as concerning.
    direction: str
    # Smallest robust standard deviation we trust. Stops a very stable
    # baseline from turning tiny changes into huge z-scores.
    scale_floor: float
    # Relative weight in the multisignal score.
    weight: float = 1.0
    # Only compare against baseline while the wearer is at rest.
    rest_only: bool = False
    # Absolute limits, flagged regardless of baseline (None = no limit).
    abs_low: float | None = None
    abs_high: float | None = None
    # Population prior (mean, sd) used before a personal baseline exists.
    prior: tuple[float, float] = (0.0, 1.0)


FEATURES: dict[str, FeatureSpec] = {
    f.name: f
    for f in [
        FeatureSpec("heart_rate", "Heart rate", "bpm", "both", 2.0, 1.0,
                    rest_only=True, abs_low=40, abs_high=130, prior=(68, 10)),
        FeatureSpec("hrv_rmssd", "HRV (RMSSD)", "ms", "down", 3.0, 0.8,
                    rest_only=True, prior=(40, 18)),
        FeatureSpec("hrv_sdnn", "HRV (SDNN)", "ms", "down", 4.0, 0.5,
                    rest_only=True, prior=(50, 20)),
        FeatureSpec("rhythm_irregularity", "Rhythm irregularity", "index", "up", 0.04, 1.4,
                    abs_high=0.55, prior=(0.12, 0.08)),
        FeatureSpec("spo2", "SpO₂", "%", "down", 0.6, 1.3,
                    abs_low=90, prior=(97, 1.2)),
        FeatureSpec("skin_temp", "Skin temperature", "°C", "up", 0.12, 0.9,
                    prior=(33.5, 0.6)),
        FeatureSpec("eda", "Electrodermal activity", "µS", "up", 0.25, 0.4,
                    rest_only=True, prior=(3.0, 1.5)),
        FeatureSpec("resp_rate", "Respiratory rate", "br/min", "both", 0.8, 0.8,
                    rest_only=True, abs_low=8, abs_high=25, prior=(15, 2.5)),
        FeatureSpec("pat_ms", "Pulse arrival time", "ms", "down", 4.0, 0.4,
                    rest_only=True, prior=(250, 30)),
        FeatureSpec("sbp", "Systolic BP", "mmHg", "up", 3.0, 0.9,
                    rest_only=True, abs_high=160, prior=(120, 12)),
        FeatureSpec("dbp", "Diastolic BP", "mmHg", "up", 2.0, 0.6,
                    rest_only=True, abs_high=100, prior=(78, 9)),
    ]
}

# Columns that describe context rather than physiology.
CONTEXT_COLUMNS = ["timestamp", "activity", "signal_quality"]


@dataclass
class EngineConfig:
    # How many days of history the baseline remembers.
    baseline_days: float = 14.0
    # Days of data needed before personal baselines are considered mature.
    warmup_days: float = 5.0
    # Minimum samples in a time-of-day bucket before that bucket is used.
    min_bucket_samples: int = 24
    # Hours per time-of-day bucket (baselines are learned per bucket so that
    # night-time and daytime physiology are not mixed).
    bucket_hours: int = 4
    # Activity (in g, accelerometer magnitude above gravity) above which the
    # wearer is treated as active and rest-only features are not scored.
    rest_activity_threshold: float = 0.08
    # Records with signal quality below this are not scored.
    min_quality: float = 0.5
    # Records whose robust |z| exceeds this are kept out of the baseline so
    # that an evolving problem does not become the new "normal".
    baseline_exclusion_z: float = 3.0
    # Smoothing (half-life in records) for per-feature evidence. Makes the
    # score respond to sustained changes rather than single outliers.
    evidence_halflife: float = 3.0
    # Sensitivity multiplier: >1 flags smaller changes, <1 is more conservative.
    sensitivity: float = 1.0
    # Score thresholds for alert levels (score is 0-100).
    watch_threshold: float = 35.0
    review_threshold: float = 60.0
    # Monte Carlo draws used to estimate score uncertainty.
    uncertainty_draws: int = 128
    random_seed: int = 7
    features: dict[str, FeatureSpec] = field(default_factory=lambda: dict(FEATURES))

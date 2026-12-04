"""Explainable multisignal patterns.

The anomaly score says *how unusual* the current physiology is. Patterns
say *which combination* of signals is unusual, in plain language, with a
proportionate follow-up suggestion. They are deliberately descriptive and
non-diagnostic: a pattern is a reason to look more closely, not a
diagnosis.

Each rule reads smoothed, signed robust z-scores (positive = above the
person's baseline) and the latest raw values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

SAFETY_NOTE = (
    "CardioSignal is an experimental research tool. It does not diagnose "
    "conditions and cannot detect a heart attack. If you have chest pain, "
    "shortness of breath, fainting, or other worrying symptoms, contact "
    "emergency services regardless of what this tool shows."
)


@dataclass(frozen=True)
class Pattern:
    id: str
    title: str
    description: str
    follow_up: str
    features: tuple[str, ...]
    rule: Callable[[dict, dict], bool]
    severity: int  # 1 = informational, 2 = worth checking, 3 = check promptly


def _z(z: dict, k: str) -> float:
    v = z.get(k, np.nan)
    return v if np.isfinite(v) else 0.0


def _v(x: dict, k: str) -> float:
    return x.get(k, np.nan)


PATTERNS: list[Pattern] = [
    Pattern(
        "rhythm_irregularity",
        "Irregular heart rhythm pattern",
        "Beat-to-beat intervals are much more irregular than usual for this person. "
        "Irregular rhythms have many causes, including extra beats and atrial fibrillation.",
        "Record a 30-second single-lead ECG when this occurs and share it with a clinician.",
        ("rhythm_irregularity", "heart_rate"),
        lambda z, x: _z(z, "rhythm_irregularity") > 2.5 or _v(x, "rhythm_irregularity") > 0.55,
        3,
    ),
    Pattern(
        "oxygenation_drop",
        "Lower blood-oxygen readings",
        "SpO₂ is below this person's usual range, possibly with faster breathing or heart rate.",
        "Re-check with a fingertip oximeter at rest. Repeated night-time dips can be worth "
        "discussing with a clinician (for example, to consider a sleep study).",
        ("spo2", "resp_rate", "heart_rate"),
        lambda z, x: _z(z, "spo2") < -2.0 or _v(x, "spo2") < 92,
        3,
    ),
    Pattern(
        "systemic_strain",
        "Raised temperature with faster heart rate / lower HRV",
        "Skin temperature is above baseline together with a higher resting heart rate or lower "
        "heart-rate variability. This combination is commonly seen when the body is fighting an "
        "infection, after poor sleep, or after alcohol.",
        "Note any symptoms, rest, stay hydrated, and consider a thermometer reading. "
        "Seek care if symptoms are significant or persist.",
        ("skin_temp", "heart_rate", "hrv_rmssd", "resp_rate"),
        lambda z, x: _z(z, "skin_temp") > 1.5 and (
            _z(z, "heart_rate") > 1.5 or _z(z, "hrv_rmssd") < -1.5 or _z(z, "resp_rate") > 1.5),
        2,
    ),
    Pattern(
        "sympathetic_activation",
        "Stress-like activation at rest",
        "Electrodermal activity and heart rate are up while HRV is down, without physical activity "
        "or fever. This often reflects psychological stress, stimulants or poor sleep.",
        "Check context (caffeine, stress, sleep). If it is persistent and unexplained, mention it "
        "at your next check-up.",
        ("eda", "heart_rate", "hrv_rmssd"),
        lambda z, x: (_z(z, "eda") > 2.0 and _z(z, "heart_rate") > 1.0
                      and _z(z, "hrv_rmssd") < -1.0 and _z(z, "skin_temp") < 1.5),
        1,
    ),
    Pattern(
        "bp_elevation",
        "Blood pressure above personal baseline",
        "Cuffless blood-pressure estimates (from pulse arrival time) are above this person's "
        "usual level. These are trend estimates, not measurements.",
        "Confirm with a validated upper-arm cuff, seated and rested, on several days.",
        ("sbp", "dbp", "pat_ms"),
        lambda z, x: _z(z, "sbp") > 2.0 or _z(z, "dbp") > 2.0 or _z(z, "pat_ms") < -2.5,
        2,
    ),
    Pattern(
        "resting_tachycardia",
        "Resting heart rate well above baseline",
        "Heart rate at rest is much higher than usual without a matching change in temperature.",
        "Check for obvious causes (caffeine, dehydration, recent exercise, stress). If it persists "
        "or comes with symptoms, contact a clinician.",
        ("heart_rate",),
        lambda z, x: _z(z, "heart_rate") > 3.0 and _z(z, "skin_temp") < 1.5,
        2,
    ),
    Pattern(
        "resting_bradycardia",
        "Resting heart rate well below baseline",
        "Heart rate at rest is much lower than usual for this person.",
        "If you feel dizzy, faint or unusually tired, contact a clinician. Note any new medication.",
        ("heart_rate",),
        lambda z, x: _z(z, "heart_rate") < -3.0 or _v(x, "heart_rate") < 40,
        2,
    ),
]


def match_patterns(smoothed_z: dict, values: dict) -> list[Pattern]:
    return [p for p in PATTERNS if p.rule(smoothed_z, values)]


PATTERN_BY_ID = {p.id: p for p in PATTERNS}

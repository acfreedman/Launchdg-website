"""Personal baseline engine.

Learns what "normal" looks like for one person, separately for sleep and
wake and for each time-of-day bucket (resting heart rate asleep at 3 am is
not the same as awake at 3 pm).

Design choices
--------------
* Robust statistics (median and MAD) so occasional artefacts do not move
  the baseline.
* A rolling memory (default 14 days) so the baseline follows slow, healthy
  changes such as fitness or seasons.
* A lag (default 24 h) before new data joins the baseline, and exclusion of
  clearly abnormal values, so that an evolving problem is not absorbed into
  "normal" before it has been noticed.
* Graceful fallback: time-of-day bucket -> all-day personal -> population
  prior, with the uncertainty of each level reported so the anomaly engine
  can widen its confidence interval.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .config import EngineConfig, FeatureSpec

MAD_TO_SD = 1.4826


@dataclass
class Reference:
    median: float
    scale: float          # robust SD, never below the feature's floor
    median_se: float      # standard error of the median estimate
    n: int
    source: str           # "bucket", "personal" or "population"


class _Store:
    """Time-ordered values for one feature (and one bucket) with a cached summary."""

    __slots__ = ("values", "times", "_cache", "_dirty")

    def __init__(self):
        self.values: deque = deque()
        self.times: deque = deque()
        self._cache = None
        self._dirty = 0

    def add(self, t: float, v: float) -> None:
        self.times.append(t)
        self.values.append(v)
        self._dirty += 1

    def prune(self, oldest: float) -> None:
        while self.times and self.times[0] < oldest:
            self.times.popleft()
            self.values.popleft()
            self._dirty += 1

    def summary(self, refresh_every: int = 6):
        if self._cache is None or self._dirty >= refresh_every:
            if self.values:
                arr = np.fromiter(self.values, float, len(self.values))
                med = float(np.median(arr))
                mad = float(np.median(np.abs(arr - med)))
                self._cache = (med, MAD_TO_SD * mad, len(arr))
            else:
                self._cache = (float("nan"), float("nan"), 0)
            self._dirty = 0
        return self._cache


class BaselineModel:
    def __init__(self, config: EngineConfig | None = None, lag_hours: float = 24.0):
        self.config = config or EngineConfig()
        self.lag_s = lag_hours * 3600.0
        self.n_buckets = 24 // self.config.bucket_hours
        self._bucket: dict[tuple[str, int], _Store] = {}
        self._all: dict[str, _Store] = {}
        self._pending: deque = deque()   # (t, feature, bucket, value) waiting out the lag
        self.first_time: float | None = None
        self.last_time: float | None = None

    # -- helpers -----------------------------------------------------------
    def bucket_of(self, hour: float, asleep: bool = False) -> int:
        """Context key: time-of-day bucket, kept separate for sleep and wake."""
        b = int(hour // self.config.bucket_hours) % self.n_buckets
        return b + (self.n_buckets if asleep else 0)

    def days_observed(self) -> float:
        if self.first_time is None or self.last_time is None:
            return 0.0
        return (self.last_time - self.first_time) / 86400.0

    def maturity(self) -> float:
        """0 when the person is new, 1 once the warm-up period has passed."""
        return float(np.clip(self.days_observed() / self.config.warmup_days, 0.0, 1.0))

    # -- queries -----------------------------------------------------------
    def reference(self, spec: FeatureSpec, hour: float, asleep: bool = False) -> Reference:
        b = self.bucket_of(hour, asleep)
        min_n = self.config.min_bucket_samples
        for store, source in ((self._bucket.get((spec.name, b)), "bucket"),
                              (self._all.get(spec.name), "personal")):
            if store is None:
                continue
            med, scale, n = store.summary()
            if n >= min_n:
                scale = max(scale, spec.scale_floor)
                se = 1.2533 * scale / np.sqrt(n)
                if source == "personal":
                    # All-day pooling mixes day and night, so trust it less.
                    se *= 2.0
                return Reference(med, scale, se, n, source)
        mean, sd = spec.prior
        return Reference(mean, max(sd, spec.scale_floor), sd, 0, "population")

    # -- updates -----------------------------------------------------------
    def observe(self, t: float, hour: float, values: dict[str, float], asleep: bool = False) -> None:
        """Queue accepted values; they join the baseline after the lag."""
        if self.first_time is None:
            self.first_time = t
        self.last_time = t
        b = self.bucket_of(hour, asleep)
        for name, v in values.items():
            if v is not None and np.isfinite(v):
                self._pending.append((t, name, b, float(v)))
        self._advance(t)

    def tick(self, t: float) -> None:
        """Advance time without new values (keeps the lag queue flowing)."""
        if self.first_time is None:
            self.first_time = t
        self.last_time = t
        self._advance(t)

    def _advance(self, now: float) -> None:
        while self._pending and now - self._pending[0][0] >= self.lag_s:
            t, name, b, v = self._pending.popleft()
            self._bucket.setdefault((name, b), _Store()).add(t, v)
            self._all.setdefault(name, _Store()).add(t, v)
        oldest = now - self.config.baseline_days * 86400.0 - self.lag_s
        for store in self._bucket.values():
            store.prune(oldest)
        for store in self._all.values():
            store.prune(oldest)

    # -- export ------------------------------------------------------------
    def snapshot(self) -> dict:
        """Current personal baseline per feature and bucket, for display."""
        out = {}
        for (name, b), store in self._bucket.items():
            med, scale, n = store.summary(refresh_every=0)
            out.setdefault(name, {})[b] = {"median": med, "scale": scale, "n": n}
        return out

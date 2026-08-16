"""Synthetic CPU-usage time series with daily + weekly seasonality.

This module only exists to produce a realistic-looking *example* series so the
Tier-1 detector in `anomaly.tier1` can be demonstrated end-to-end. In a real
system you would replace `generate_cpu_series` with reads from your metrics
backend (Prometheus / VictoriaMetrics / InfluxDB).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

HOURS_PER_WEEK = 7 * 24  # 168


@dataclass
class Point:
    timestamp: datetime
    value: float
    is_anomaly: bool  # ground-truth label for the *injected spikes* only


def _gauss(x: float, center: float, width: float) -> float:
    """Un-normalised Gaussian bump used to shape the daily load profile."""
    return math.exp(-((x - center) ** 2) / (2.0 * width * width))


def expected_cpu(hour_of_week: int) -> float:
    """Deterministic daily + weekly CPU profile for a given hour of the week.

    ``hour_of_week`` is in [0, 168): 0 = Monday 00:00, 167 = Sunday 23:00.

    Weekdays get two business-hour humps (morning + afternoon) and a small
    evening bump; weekends are flat and lower. This is the *signal* the detector
    has to learn from data — it is never told this function.
    """
    day = hour_of_week // 24
    hour = hour_of_week % 24

    if day >= 5:  # Saturday, Sunday
        return 18.0 + 10.0 * _gauss(hour, 14.0, 5.0)

    return (
        30.0
        + 35.0 * _gauss(hour, 10.0, 3.0)   # morning peak
        + 25.0 * _gauss(hour, 15.0, 2.5)   # afternoon peak
        + 8.0 * _gauss(hour, 20.0, 2.0)    # evening bump
    )


def generate_cpu_series(
    *,
    start: datetime,
    n_weeks: int = 12,
    noise_sigma: float = 3.0,
    n_spikes: int = 16,
    spike_magnitude: float = 30.0,
    spike_after_week: float = 4.0,
    level_shift_after_week: float = 8.0,
    level_shift: float = 12.0,
    seed: int = 7,
) -> list[Point]:
    """Generate an hourly CPU series with two kinds of injected change.

    * **Spikes** — a few points pulled up by ~`spike_magnitude` (a one-off CPU
      burst, e.g. a runaway job). Labelled `is_anomaly=True`; the detector
      should flag these *and then forget them*.
    * **Level shift** — after `level_shift_after_week` the whole baseline rises
      by `level_shift` (e.g. a deployment that permanently raises load). This is
      NOT labelled: it should be flagged briefly, then absorbed into "normal" as
      the online model adapts.
    """
    rng = random.Random(seed)
    n_points = n_weeks * HOURS_PER_WEEK

    # Distinct spike indices, strictly inside the evaluation region.
    eval_start = int(spike_after_week * HOURS_PER_WEEK)
    spike_idx = set(rng.sample(range(eval_start, n_points), n_spikes))

    points: list[Point] = []
    shift_start = int(level_shift_after_week * HOURS_PER_WEEK)

    for i in range(n_points):
        ts = start + timedelta(hours=i)
        hour_of_week = i % HOURS_PER_WEEK
        value = expected_cpu(hour_of_week)

        # Gentle upward drift + i.i.d. noise.
        value += 6.0 * (i / n_points)
        value += rng.gauss(0.0, noise_sigma)

        # Permanent level shift (a legitimate regime change).
        if i >= shift_start:
            value += level_shift

        is_anomaly = False
        if i in spike_idx:
            value += spike_magnitude + rng.uniform(0.0, 10.0)
            is_anomaly = True

        points.append(Point(ts, value, is_anomaly))

    return points


def hour_of_week(ts: datetime, start: datetime) -> int:
    """Feature used by the detector: the hour index within a repeating week."""
    return int((ts - start).total_seconds() // 3600) % HOURS_PER_WEEK

"""Tier-1 anomaly detector: seasonal residual + robust adaptive threshold.

This is the "cheap always-on scorer" stage from
`research/anomaly-detection-cheap-scalable-online.md` (§3.1, §3.2, §7 item 1).

The recipe, applied to a CPU metric with daily + weekly seasonality:

1. **Model the expected value as ``level + seasonal[hour_of_week]``.**

   * ``seasonal`` is a 168-bin shape (one value per hour of the week). A single
     bin key captures the daily cycle (24 bins) *and* the weekly cycle (168
     bins) at once — no separate "daily vs weekly" model is needed. It is
     learned once at warm-up (median per bin) and kept fixed.
   * ``level`` is a *single global float* — "how high is load right now,
     overall" — updated **every point**, not once a week. This separation is the
     whole trick: the seasonal shape changes slowly, but the overall level can
     jump (a deployment, a marketing event) and must be tracked quickly. It is
     the "level vs season" split of Holt-Winters/ETS, minus the trend term.

2. **Residual.**  ``residual = observed - (level + seasonal[bin])``. Seasonality
   is removed by subtraction, so what remains is the "unexplained" part: noise,
   spikes, regime shifts.

3. **Robust scale.** One number ``scale`` estimating the *typical* size of the
   residual, from the median absolute deviation (MAD) of recent residuals
   (a bounded rolling buffer). MAD is robust to a handful of big spikes (unlike
   the standard deviation) and, because the level absorbs a level shift within
   a day, the shift never dominates the buffer.

4. **Score + threshold.**  ``score = |residual| / scale``; flag when ``score > k``.
   ``k`` is the one tunable knob (default 3.5 ≈ the classic 3-sigma control
   limit).

State is tiny: the 168-bin seasonal table + one level float + a bounded residual
buffer (default 336 floats) ≈ a few KB/series — within the per-series budget
that scales to 150M series (see the note's §2 table). The buffer keeps the
scale robust; in a hot path you can recompute it *periodically* (Uber Argos
recomputes thresholds hourly) or swap in an O(1) quantile sketch.

Key detail — *adapt without being poisoned by anomalies* (Anodot §3.3 / Uber
Argos, both cited in the note): when a point is flagged we shrink the level's
learning rate so a spike is not absorbed into "normal"; a *persistent* change is
still learned, because many consecutive updates move the level and, the moment
the residual falls back under the threshold, the full learning rate returns.
"""

from __future__ import annotations

import math
from collections import deque
from statistics import median

# 1 / Φ⁻¹(0.75): makes MAD a consistent estimator of σ for Gaussian data.
MAD_TO_SIGMA = 1.4826


class SeasonalResidualDetector:
    """Online seasonal-residual detector with a robust adaptive threshold.

    State:
      ``seasonal``        — zero-mean seasonal shape per hour-of-week (168 floats)
      ``level``           — global level (one float, updated every point)
      ``_resid_buffer``   — bounded deque of recent residuals (default 336)
      ``scale``           — robust residual scale σ̂ (one float)
    """

    def __init__(
        self,
        n_bins: int = 168,
        threshold: float = 3.5,
        level_alpha: float = 0.15,
        anomaly_level_damp: float = 0.2,
        window: int = 336,
        min_scale: float = 1e-6,
    ):
        self.n_bins = n_bins
        self.threshold = threshold
        self.level_alpha = level_alpha
        self.anomaly_level_damp = anomaly_level_damp
        self.min_scale = min_scale

        self.seasonal: list[float] = [0.0] * n_bins
        self.level: float = 0.0
        self._resid_buffer: deque[float] = deque(maxlen=window)
        self.scale: float = min_scale

    # -- helpers ------------------------------------------------------------
    def expected(self, hour_of_week: int) -> float:
        """Predicted value for a bin *before* seeing the next observation."""
        return self.level + self.seasonal[hour_of_week]

    def _recompute_scale(self) -> float:
        if not self._resid_buffer:
            return self.min_scale
        med = median(self._resid_buffer)
        mad = median(abs(r - med) for r in self._resid_buffer)
        return max(mad * MAD_TO_SIGMA, self.min_scale)

    # -- warm start ---------------------------------------------------------
    def fit(
        self, hour_of_week: list[int], values: list[float]
    ) -> "SeasonalResidualDetector":
        """Bootstrap the seasonal shape, level, and scale from a warm-up window.

        Run once (e.g. on 2–4 weeks of history); afterwards `update` keeps the
        model online. The *median* (not the mean) makes the seasonal shape
        robust to any anomalies hiding in the warm-up window. (Note: with few
        samples per bin the warm-up scale slightly *underestimates* σ — it
        converges as more points flow through the rolling buffer.)
        """
        per_bin: list[list[float]] = [[] for _ in range(self.n_bins)]
        for h, v in zip(hour_of_week, values):
            per_bin[h].append(v)

        medians = [median(xs) if xs else None for xs in per_bin]
        known = [m for m in medians if m is not None]
        self.level = sum(known) / len(known) if known else 0.0

        for b, m in enumerate(medians):
            if m is not None:
                self.seasonal[b] = m - self.level  # zero-mean shape

        for h, v in zip(hour_of_week, values):
            if medians[h] is not None:
                self._resid_buffer.append(v - self.expected(h))

        self.scale = self._recompute_scale()
        return self

    # -- online -------------------------------------------------------------
    def update(self, hour_of_week: int, value: float) -> tuple[float, float, bool]:
        """Score one point and update the model state.

        Returns ``(score, residual, is_anomaly)``. The scale is recomputed from
        the rolling buffer (O(window) here; make it periodic/O(1) in production).
        """
        residual = value - self.expected(hour_of_week)
        score = abs(residual) / self.scale
        is_anomaly = score > self.threshold

        # The buffer's median/MAD is robust to both spikes *and* (brief) level
        # shifts, so it is safe to append every residual, anomalous or not.
        self._resid_buffer.append(residual)
        self.scale = self._recompute_scale()

        # Anomaly-aware learning rate (Anodot's policy): don't let a spike drag
        # the level. A persistent shift applies many damped updates (every
        # point), so it is still learned — just more cautiously.
        la = self.level_alpha * self.anomaly_level_damp if is_anomaly else self.level_alpha
        self.level += la * residual

        return score, residual, is_anomaly

    def score(self, hour_of_week: int, value: float) -> tuple[float, float, bool]:
        """Score WITHOUT updating state (pure residual-vs-threshold view)."""
        residual = value - self.expected(hour_of_week)
        score = abs(residual) / self.scale
        return score, residual, score > self.threshold

"""Run the Tier-1 detector on a synthetic seasonal CPU metric and plot it.

Usage:
    uv run python -m examples.tier1_cpu

Walk-through (full intuition in `research/tier1-seasonal-residual.md`):

  1. Generate ~12 weeks of hourly CPU with daily + weekly seasonality, noise, a
     few injected spikes, and a permanent level shift.
  2. Warm-start the detector on the first 4 weeks (``fit``).
  3. Stream the remaining 8 weeks through ``update`` one point at a time — the
     "online training" behaviour: a cheap state update per point.
  4. Compare against (a) ground-truth spikes and (b) a ready-made
     Holt-Winters forecaster (``statsmodels``) used as a batch, non-adapting
     baseline — showing why the *online* part matters.

Plots are written to ``output/tier1_cpu.png``.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write a file, don't open a window
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from anomaly.synthetic import HOURS_PER_WEEK, generate_cpu_series, hour_of_week
from anomaly.tier1 import MAD_TO_SIGMA, SeasonalResidualDetector

TRAIN_WEEKS = 4
THRESHOLD = 3.5
N_WEEKS = 12
LEVEL_SHIFT_AFTER_WEEK = 8.0

OUT_DIR = Path(__file__).resolve().parent.parent / "output"


def robust_scale(residuals: np.ndarray) -> float:
    """σ̂ = 1.4826 · MAD (same robust scale used by the online detector)."""
    med = np.median(residuals)
    return float(MAD_TO_SIGMA * np.median(np.abs(residuals - med)))


def evaluate(flags: list[int], gt: list[int], window: int = 1) -> tuple[int, int, list[int]]:
    """Return (caught, missed, false_positives) for a ±`window`-hour match."""
    caught = sum(1 for g in gt if any(abs(f - g) <= window for f in flags))
    fp = [f for f in flags if not any(abs(f - g) <= window for g in gt)]
    return caught, len(gt) - caught, fp


def main() -> None:
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)  # a Monday
    points = generate_cpu_series(
        start=start,
        n_weeks=N_WEEKS,
        seed=7,
        level_shift_after_week=LEVEL_SHIFT_AFTER_WEEK,
    )

    train = points[: TRAIN_WEEKS * HOURS_PER_WEEK]
    eval_pts = points[TRAIN_WEEKS * HOURS_PER_WEEK :]

    how = [hour_of_week(p.timestamp, start) for p in points]
    train_how = how[: TRAIN_WEEKS * HOURS_PER_WEEK]
    eval_how = how[TRAIN_WEEKS * HOURS_PER_WEEK :]

    # --- online detector (Tier-1) -----------------------------------------
    det = SeasonalResidualDetector(threshold=THRESHOLD)
    det.fit(train_how, [p.value for p in train])
    seasonal_shape = list(det.seasonal)  # snapshot before online updates
    print(f"Warm-start: fit on {len(train)} points ({TRAIN_WEEKS} weeks)")
    print(f"Initial robust scale sigma_hat = {det.scale:.2f} (noise sigma = 3.0)\n")

    observed, expected, scale_hist, scores, residuals, flags = [], [], [], [], [], []
    for i, p in enumerate(eval_pts):
        expected.append(det.expected(eval_how[i]))   # prediction *before* update
        scale_hist.append(det.scale)
        s, r, a = det.update(eval_how[i], p.value)
        observed.append(p.value)
        scores.append(s)
        residuals.append(r)
        if a:
            flags.append(i)

    gt = [i for i, p in enumerate(eval_pts) if p.is_anomaly]
    caught, missed, fp = evaluate(flags, gt)

    # --- ready-made forecaster (statsmodels Holt-Winters, batch) ----------
    # Same "residual + robust threshold" logic, but with the *expected value*
    # supplied by a library forecaster instead of the online level+seasonal.
    hw_model = ExponentialSmoothing(
        np.asarray([p.value for p in train]),
        trend=None,
        seasonal="add",
        seasonal_periods=HOURS_PER_WEEK,
    ).fit()
    hw_forecast = np.asarray(hw_model.forecast(len(eval_pts)), dtype=float)

    in_sample = np.asarray([p.value for p in train]) - np.asarray(hw_model.fittedvalues)
    in_sample = in_sample[~np.isnan(in_sample)]
    hw_scale = robust_scale(in_sample)
    hw_resid = np.asarray([p.value for p in eval_pts]) - hw_forecast
    hw_flags = [i for i, r in enumerate(hw_resid) if abs(r) / hw_scale > THRESHOLD]
    hw_caught, _, hw_fp = evaluate(hw_flags, gt)

    # --- text summary -----------------------------------------------------
    print("Results on the evaluation window (weeks 5-12):")
    print(f"  {'method':<38}{'recall':>10}{'false positives':>18}")
    print(f"  {'online (level + seasonal, adapts)':<38}{f'{caught}/{len(gt)}':>10}{len(fp):>18}")
    print(f"  {'Holt-Winters (statsmodels, batch)':<38}{f'{hw_caught}/{len(gt)}':>10}{len(hw_fp):>18}")
    print()
    print("  Both catch every spike. Holt-Winters is fitted *once* on the warm-up,")
    print("  so it cannot adapt to the level shift and flags everything after it -")
    print("  that is what a daily refit (or the online decay) fixes. See the note.")
    print()

    # --- plots ------------------------------------------------------------
    ts_all = [p.timestamp for p in points]
    vals_all = [p.value for p in points]
    ts_eval = [p.timestamp for p in eval_pts]

    spike_idx = {i for i, p in enumerate(points) if p.is_anomaly}
    shift_start_ts = start + timedelta(weeks=LEVEL_SHIFT_AFTER_WEEK)
    train_end_ts = ts_all[TRAIN_WEEKS * HOURS_PER_WEEK - 1]

    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    ax1, ax2, ax3, ax4 = axes.flat

    # (1) Full series + injected anomalies + shift region.
    ax1.plot(ts_all, vals_all, lw=0.7, label="CPU usage")
    ax1.scatter(
        [ts_all[i] for i in spike_idx],
        [vals_all[i] for i in spike_idx],
        color="red", s=22, zorder=5, label="injected spike",
    )
    ax1.axvspan(shift_start_ts, ts_all[-1], color="orange", alpha=0.15,
                label="level shift (+12)")
    ax1.axvline(train_end_ts, color="gray", ls="--", lw=1, label="warm-start end")
    ax1.set_title("Synthetic CPU (daily + weekly seasonality)")
    ax1.set_ylabel("CPU %")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax1.grid(alpha=0.3)

    # (2) Learned seasonal shape (168 bins = hour of week).
    ax2.plot(range(HOURS_PER_WEEK), seasonal_shape, lw=1.2, color="#2ca02c")
    ax2.axhline(0, color="gray", lw=0.8, ls=":")
    ax2.axvspan(5 * 24, 7 * 24, color="gray", alpha=0.1, label="weekend")
    ax2.set_title("Learned seasonal shape (168 bins = hour of week)")
    ax2.set_xlabel("hour of week (0 = Mon 00:00)")
    ax2.set_ylabel("seasonal deviation from level")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    # (3) Evaluation window: observed vs online baseline + band + HW forecast.
    k = THRESHOLD
    ax3.plot(ts_eval, observed, lw=0.6, label="observed")
    ax3.plot(ts_eval, expected, lw=1.2, color="#2ca02c", label="online baseline")
    band_lo = [e - k * s for e, s in zip(expected, scale_hist)]
    band_hi = [e + k * s for e, s in zip(expected, scale_hist)]
    ax3.fill_between(ts_eval, band_lo, band_hi, color="#2ca02c", alpha=0.12,
                     label=f"±{k}σ band")
    ax3.plot(ts_eval, hw_forecast, lw=1.0, color="purple", ls="--",
             label="Holt-Winters forecast (batch)")
    ax3.scatter(
        [ts_eval[i] for i in flags],
        [observed[i] for i in flags],
        color="red", s=28, zorder=5, label="detected anomaly",
    )
    ax3.set_title("Evaluation window: residual vs adaptive threshold")
    ax3.set_ylabel("CPU %")
    ax3.legend(loc="upper left", fontsize=8)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax3.grid(alpha=0.3)

    # (4) Anomaly score vs threshold (online).
    ax4.plot(ts_eval, scores, lw=0.7, label="score = |residual| / σ")
    ax4.axhline(k, color="red", ls="--", lw=1, label=f"threshold k = {k}")
    ax4.scatter(
        [ts_eval[i] for i in flags],
        [scores[i] for i in flags],
        color="red", s=20, zorder=5,
    )
    ax4.set_title("Anomaly score (online)")
    ax4.set_xlabel("time")
    ax4.set_ylabel("score")
    ax4.legend(loc="upper left", fontsize=8)
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax4.grid(alpha=0.3)

    fig.tight_layout()
    OUT_DIR.mkdir(exist_ok=True)
    out_path = OUT_DIR / "tier1_cpu.png"
    fig.savefig(out_path, dpi=130)
    print(f"Plot saved to {out_path}")


if __name__ == "__main__":
    main()

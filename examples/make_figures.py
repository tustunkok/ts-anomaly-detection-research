"""Generate the figures embedded in ``research/tier1-seasonal-residual.md``.

Run:
    uv run python -m examples.make_figures

Writes PNGs into ``research/figures/`` (tracked in git, so the note renders
them wherever the repo is cloned).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write files, don't open a window
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from anomaly.synthetic import HOURS_PER_WEEK, generate_cpu_series, hour_of_week
from anomaly.tier1 import MAD_TO_SIGMA, SeasonalResidualDetector

FIG_DIR = Path(__file__).resolve().parent.parent / "research" / "figures"

TRAIN_WEEKS = 4
THRESHOLD = 3.5
N_WEEKS = 12
LEVEL_SHIFT_AFTER_WEEK = 8.0

BLUE = "#1f77b4"
GREEN = "#2ca02c"
ORANGE = "#ff7f0e"
PURPLE = "#9467bd"
RED = "#d62728"


def build() -> dict:
    """Generate the data and run the online detector once; return everything."""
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

    det = SeasonalResidualDetector(threshold=THRESHOLD)
    det.fit(train_how, [p.value for p in train])
    seasonal = list(det.seasonal)
    level0 = det.level  # frozen level (pre-update) for the "no adaptation" view

    observed, expected, scale_hist, scores, residuals, flags = [], [], [], [], [], []
    for i, p in enumerate(eval_pts):
        expected.append(det.expected(eval_how[i]))
        scale_hist.append(det.scale)
        s, r, a = det.update(eval_how[i], p.value)
        observed.append(p.value)
        scores.append(s)
        residuals.append(r)
        if a:
            flags.append(i)

    gt = [i for i, p in enumerate(eval_pts) if p.is_anomaly]
    return dict(
        start=start,
        points=points,
        eval_pts=eval_pts,
        eval_how=eval_how,
        seasonal=seasonal,
        level0=level0,
        observed=observed,
        expected=expected,
        scale_hist=scale_hist,
        scores=scores,
        residuals=residuals,
        flags=flags,
        gt=gt,
    )


def save(fig, name: str) -> None:
    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def fig1_decomposition(d: dict) -> None:
    """§2 — one week of CPU, split into expected (level + seasonal) and residual."""
    k = THRESHOLD
    week = range(HOURS_PER_WEEK)  # first evaluation week = one full week
    sigma = float(np.median(d["scale_hist"][:HOURS_PER_WEEK]))
    y_max = max(d["observed"][:HOURS_PER_WEEK])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ax1.scatter(week, d["observed"][:HOURS_PER_WEEK], s=10, color=BLUE, alpha=0.5,
                label="observed")
    ax1.plot(week, d["expected"][:HOURS_PER_WEEK], color=GREEN, lw=1.6,
             label="expected = level + seasonal[hour]")
    ax1.axhline(d["level0"], color=ORANGE, lw=1.2, ls="--",
                label=f"global level = {d['level0']:.1f}")
    ax1.axvspan(5 * 24, 7 * 24, color="gray", alpha=0.08)
    ax1.text(6 * 24, y_max * 0.97, "weekend", ha="center", fontsize=9)
    ax1.set_title("Observed CPU vs the model's expectation (one week)")
    ax1.set_ylabel("CPU %")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(alpha=0.3)

    ax2.scatter(week, d["residuals"][:HOURS_PER_WEEK], s=10, color=BLUE, alpha=0.5,
                label="residual")
    ax2.axhline(0, color="gray", lw=0.8)
    ax2.axhspan(-k * sigma, k * sigma, color=GREEN, alpha=0.12,
                label=f"±{k}σ̂ band (σ̂ = {sigma:.1f})")
    ax2.set_title("Residual after subtracting the expectation (seasonality removed)")
    ax2.set_xlabel("hour of week (0 = Mon 00:00)")
    ax2.set_ylabel("residual")
    ax2.legend(loc="upper left", fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    save(fig, "fig1_decomposition.png")


def fig2_mad_vs_std() -> None:
    """§4 — a few outliers inflate the std but not the MAD."""
    rng = np.random.default_rng(0)
    clean = rng.normal(0, 1, 2000)
    ns = np.arange(0, 2600, 100)

    std_est, mad_est = [], []
    for n in ns:
        x = np.concatenate([clean, np.full(int(n), 25.0)])
        std_est.append(x.std())
        med = np.median(x)
        mad_est.append(MAD_TO_SIGMA * np.median(np.abs(x - med)))

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(ns, std_est, color=BLUE, lw=2, label="standard deviation (σ)")
    ax.plot(ns, mad_est, color=GREEN, lw=2, label="1.4826 · MAD (σ̂)")
    ax.axvline(2000, color=RED, ls="--", lw=1, label="50% of the data are outliers")
    ax.axhline(1.0, color="gray", lw=0.8, ls=":")
    ax.set_xlabel("number of +25σ outliers injected into 2000 clean points")
    ax.set_ylabel("estimated scale")
    ax.set_title("Robustness: MAD ignores outliers until they are ~half the data")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    ax.annotate("σ̂ stays ≈ 1\n(the true σ of the clean data)",
                xy=(250, 1.05), xytext=(700, 2.0), fontsize=9,
                arrowprops=dict(arrowstyle="->", color=GREEN))
    fig.tight_layout()
    save(fig, "fig2_mad_vs_std.png")


def fig3_adaptation(d: dict) -> None:
    """§6 — the online baseline adapts to a level shift; a frozen one doesn't."""
    shift_local = int((LEVEL_SHIFT_AFTER_WEEK - TRAIN_WEEKS) * HOURS_PER_WEEK)
    lo, hi = shift_local - 24, shift_local + 96
    idx = list(range(lo, hi))
    ts = [d["eval_pts"][i].timestamp for i in idx]  # datetime objects

    frozen_expected = [
        d["level0"] + d["seasonal"][d["eval_how"][i]] for i in idx
    ]
    flag_set = set(d["flags"])
    flags_in = [i for i in idx if i in flag_set]
    y_max = max(d["observed"][i] for i in idx)

    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.plot(ts, [d["observed"][i] for i in idx], lw=0.8, color=BLUE, label="observed")
    ax.plot(ts, [d["expected"][i] for i in idx], lw=1.6, color=GREEN,
            label="online baseline (adapts)")
    ax.plot(ts, frozen_expected, lw=1.4, color=ORANGE, ls="--",
            label="frozen baseline (no update)")
    ax.scatter([ts[i - lo] for i in flags_in],
               [d["observed"][i] for i in flags_in],
               color=RED, s=30, zorder=5, label="flagged")

    shift_ts = d["eval_pts"][shift_local].timestamp
    ax.axvline(shift_ts, color="gray", ls=":", lw=1)
    ax.annotate("level shift (+12)",
                xy=(shift_ts, y_max),
                xytext=(shift_ts + timedelta(hours=10), y_max * 0.99),
                fontsize=9, ha="left")
    ax.set_title("Anomaly-aware learning: the shift is flagged briefly, then absorbed")
    ax.set_ylabel("CPU %")
    ax.legend(loc="upper left", fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "fig3_adaptation.png")


def fig4_overview(d: dict) -> None:
    """Top-of-note overview: series, seasonal shape, residual + band, score."""
    ts_all = [p.timestamp for p in d["points"]]
    vals_all = [p.value for p in d["points"]]
    ts_eval = [p.timestamp for p in d["eval_pts"]]
    spike_idx = {i for i, p in enumerate(d["points"]) if p.is_anomaly}
    shift_start_ts = d["start"] + timedelta(weeks=LEVEL_SHIFT_AFTER_WEEK)
    train_end_ts = ts_all[TRAIN_WEEKS * HOURS_PER_WEEK - 1]
    k = THRESHOLD

    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    ax1, ax2, ax3, ax4 = axes.flat

    ax1.plot(ts_all, vals_all, lw=0.7, color=BLUE, label="CPU usage")
    ax1.scatter([ts_all[i] for i in spike_idx], [vals_all[i] for i in spike_idx],
                color=RED, s=20, zorder=5, label="injected spike")
    ax1.axvspan(shift_start_ts, ts_all[-1], color=ORANGE, alpha=0.15,
                label="level shift (+12)")
    ax1.axvline(train_end_ts, color="gray", ls="--", lw=1, label="warm-start end")
    ax1.set_title("Synthetic CPU (daily + weekly seasonality)")
    ax1.set_ylabel("CPU %")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax1.grid(alpha=0.3)

    ax2.plot(range(HOURS_PER_WEEK), d["seasonal"], lw=1.2, color=GREEN)
    ax2.axhline(0, color="gray", lw=0.8, ls=":")
    ax2.axvspan(5 * 24, 7 * 24, color="gray", alpha=0.1, label="weekend")
    ax2.set_title("Learned seasonal shape (168 bins)")
    ax2.set_xlabel("hour of week")
    ax2.set_ylabel("seasonal deviation")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    band_lo = [e - k * s for e, s in zip(d["expected"], d["scale_hist"])]
    band_hi = [e + k * s for e, s in zip(d["expected"], d["scale_hist"])]
    ax3.plot(ts_eval, d["observed"], lw=0.6, color=BLUE, label="observed")
    ax3.plot(ts_eval, d["expected"], lw=1.2, color=GREEN, label="online baseline")
    ax3.fill_between(ts_eval, band_lo, band_hi, color=GREEN, alpha=0.12,
                     label=f"±{k}σ̂ band")
    ax3.scatter([ts_eval[i] for i in d["flags"]],
                [d["observed"][i] for i in d["flags"]],
                color=RED, s=26, zorder=5, label="detected anomaly")
    ax3.set_title("Evaluation window: residual vs adaptive threshold")
    ax3.set_ylabel("CPU %")
    ax3.legend(loc="upper left", fontsize=8)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax3.grid(alpha=0.3)

    ax4.plot(ts_eval, d["scores"], lw=0.7, color=BLUE, label="score = |residual| / σ̂")
    ax4.axhline(k, color=RED, ls="--", lw=1, label=f"threshold k = {k}")
    ax4.scatter([ts_eval[i] for i in d["flags"]],
                [d["scores"][i] for i in d["flags"]],
                color=RED, s=20, zorder=5)
    ax4.set_title("Anomaly score")
    ax4.set_xlabel("time")
    ax4.set_ylabel("score")
    ax4.legend(loc="upper left", fontsize=8)
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax4.grid(alpha=0.3)

    fig.tight_layout()
    save(fig, "fig4_overview.png")


def main() -> None:
    d = build()
    fig4_overview(d)
    fig1_decomposition(d)
    fig2_mad_vs_std()
    fig3_adaptation(d)


if __name__ == "__main__":
    main()

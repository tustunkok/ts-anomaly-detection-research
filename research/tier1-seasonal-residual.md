# Tier-1 Anomaly Detection — Seasonal Residual + Robust Adaptive Threshold

**Status:** Method notes + runnable example (companion to `anomaly-detection-cheap-scalable-online.md`)
**Code:** `anomaly/tier1.py` (detector), `anomaly/synthetic.py` (data), `examples/tier1_cpu.py` (demo + plots)
**Run:** `uv run python -m examples.tier1_cpu`

This note explains, in depth, the *cheapest* detector in the hierarchy from the
sibling note — the "Tier 1 always-on scorer" that runs on every series and every
point, in O(1) state per series. It works on a CPU metric with **daily + weekly
seasonality**, but the recipe generalises to any metric with a repeating shape.

---

## 1. The one-sentence idea

> **Predict what the metric *should* be, subtract it, and scream when what's left is large.**

Almost all cheap anomaly detection is this. For a CPU metric that is low at
night, high on weekday afternoons, and lower on weekends, the raw value is *not*
the signal of interest — the **residual** (value minus "what it normally is at
this hour of the week") is. A spike that would be invisible on a plot of the raw
series (because it sits on top of a tall weekday peak) jumps out of the residual
immediately.

So Tier 1 is three small pieces:

1. a model of the **expected value**,
2. a measure of the **residual** = observed − expected,
3. an **adaptive threshold** that decides when a residual is "too big", without
   anyone hand-tuning 150 million thresholds.

![Overview: synthetic CPU series, learned seasonal shape, residual vs adaptive
threshold, and the anomaly score](figures/fig4_overview.png)

*Top-left: the raw series with injected spikes and a permanent level shift.
Top-right: the 168-bin seasonal shape the detector learned. Bottom-left: the
evaluation window — observed vs the online baseline with its ±kσ̂ threshold
band, anomalies marked. Bottom-right: the same information as a score, with the
threshold as a horizontal line at k = 3.5.*

---

## 2. Step 1 — the expected value: `level + seasonal[hour_of_week]`

### 2.1 Why "hour of the week" captures daily *and* weekly seasonality at once

A metric with both daily and weekly patterns is a function of **where we are in
the week**. There are 168 hours in a week, so we keep a 168-bin table: bin 0 is
Monday 00:00–01:00, bin 23 is Monday 23:00, bin 24 is Tuesday 00:00, …, bin 167
is Sunday 23:00.

That single index captures *both* cycles:

* the **daily** cycle is the repetition every 24 bins (bin 10 = Tue 10:00 vs
  bin 34 = Wed 10:00 are different *days* but the same *time of day*);
* the **weekly** cycle is the fact that bins 120–167 (the weekend) look
  different from bins 0–119.

You do **not** need two separate models ("one for daily, one for weekly"). One
168-bin table is the whole seasonal model. (If you also cared about
yearly/monthly, you'd add more bin keys — that's the "calendar" dimension
vmanomaly's `temporal_envelope` adds.)

### 2.2 Why split into a *level* and a *seasonal shape*?

A naive version would just store one number per bin — the median of that
hour-of-week — and predict it. That captures seasonality but has a serious flaw:
**each bin is visited only once a week.** If a deployment permanently raises
load by 12 points at, say, Monday 00:00, the Monday-00:00 bin is the *only* one
that learns about it, and only one update per week. The baseline would take
*many weeks* to catch up, and every other bin would stay wrong.

The fix is the classic **level + seasonality** decomposition (this is exactly
what Holt-Winters/ETS does, minus the trend term):

```
expected(t) = level + seasonal[hour_of_week(t)]
```

* `seasonal[·]` is a **zero-mean** 168-bin shape — it says *"how much higher or
  lower than average is this slot of the week"*. It changes slowly (business
  hours don't move week to week), so we learn it once at warm-up (median per
  bin) and leave it fixed.
* `level` is **one global float** — *"how high is load right now, overall"* —
  and it is updated **every point**, not once a week.

The level term is what makes the detector adapt to a regime change in ~a day
instead of ~a month. When the whole baseline shifts up, every point's residual
is positive, the level drifts up quickly, and the residuals return to ~0. The
seasonal shape stays intact because the *shape* didn't change, only the *height*.

> In the demo, the synthetic series has a small linear drift too; the global
> level absorbs it the same way — it doubles as a very mild trend tracker.

![One week of CPU, decomposed: observed points cluster around the green
expected line (global level + seasonal shape); subtracting it leaves the flat
residual in the lower panel](figures/fig1_decomposition.png)

*The decomposition in action. Top: one week of observed CPU (blue dots) sits on
top of the model's expectation (green) — the dashed orange line is the global
`level`, and the green curve's shape *is* the `seasonal[hour_of_week]` term.
Bottom: the residual after subtraction is flat, zero-centred noise — the
seasonality is gone and only the "unexplained" part remains.*

### 2.3 A note on the warm-up

`fit()` computes each bin's **median** (not the mean) over a few weeks of
history. Median is used because it is robust: if a couple of anomalies hide in
the warm-up window, they don't drag the learned shape. A real system would warm
up on 2–4 weeks and then either (a) keep updating online (this detector), or
(b) refit the seasonal table daily — the "daily batch" mode from the sibling
note.

---

## 3. Step 2 — the residual

```
residual(t) = observed(t) − expected(t) = observed(t) − (level + seasonal[bin])
```

After this subtraction, the predictable part (seasonality) is gone and what's
left is the "unexplained" part:

* **noise** — small, symmetric, roughly Gaussian, σ ≈ a few percent;
* **spikes** — a few large one-off points (a runaway job);
* **regime shifts** — a sustained step (a deployment, a traffic migration).

The whole game is now: *separate the spikes from the noise, and let the regime
shift through*. That's the next two steps.

---

## 4. Step 3 — a *robust* scale (MAD, not standard deviation)

To call a residual "big" we need to know what "normal-sized" is. The obvious
choice is the standard deviation — and it is the wrong choice here, because the
standard deviation is **not robust**:

* one +40 spike in a window of hundreds of points inflates σ noticeably, which
  *hides* the very spikes you're looking for (the threshold rises to accommodate
  the outliers — "the anomaly defines the new normal");
* a level shift does the same.

The robust alternative is the **median absolute deviation**:

```
MAD = median( | residual − median(residual) | )
σ̂   = 1.4826 · MAD            # makes σ̂ a consistent estimate of σ for Gaussian data
```

MAD is robust because the median ignores *up to half* the points. A handful of
spikes — or a brief level shift that the `level` term absorbs within a day — never
moves it. Two properties matter here:

* **50% breakdown point.** Up to (almost) half the buffer can be garbage before
  the estimate moves. No single spike, and no short burst, can inflate it.
* **Translation invariance.** If *every* residual shifts by +12 (a level shift
  before `level` catches up), the median shifts but `|r − median|` is unchanged,
  so MAD is unchanged. A pure level shift does **not** look like "more noise".

![Why not the standard deviation: as outliers are injected, σ̂ estimated by the
sample standard deviation blows up immediately, while 1.4826·MAD stays pinned at
the true σ until outliers are ~half the data](figures/fig2_mad_vs_std.png)

*Robustness in one picture. 2000 clean Gaussian points; we inject increasing
numbers of +25σ outliers. The sample standard deviation inflates immediately —
and the threshold would rise with it, hiding the anomalies it should catch. The
MAD-based estimate stays at the true σ = 1 until the outliers are about half the
data (its 50% breakdown point).*

The scale is computed from a **bounded rolling buffer** of the most recent
residuals (default 336, i.e. 2 weeks of hourly data), so "normal" is always
defined by *recent* history and adapts as the metric's volatility changes.

> Production note: recomputing the median over the buffer is O(window) per
> point. For a hot path you'd recompute it periodically (Uber Argos recomputes
> its thresholds hourly) or swap in an O(1) quantile sketch — the *state* stays
> a few KB either way, which is what actually matters at 150M series.

---

## 5. Step 4 — score and threshold

```
score = |residual| / σ̂          # a robust z-score
flag  = score > k               # k ≈ 3.5 (the classic 3-sigma control limit)
```

Everything collapses to a single dimensionless number: *how many "typical
residuals" big is this point?* `k` is the **one tunable knob** in the whole
detector. `k = 3`–`3.5` is the statistical-process-control default and, because
the scale is robust, it means roughly the same thing on every series — so you do
*not* have to hand-tune per metric (the sibling note's "learned, not manual"
point).

The threshold *band* in the plots is just `expected ± k·σ̂`; the score series
is the residual re-scaled so the band is a horizontal line at `k`.

---

## 6. The subtle part — *adapt, but don't absorb the anomalies*

A naive online model would update `level` toward every observation at full
speed. That's a bug: a +40 spike would immediately drag the level up by a chunk,
the spike would be "learned" as normal, and the *next* spike would be judged
against a poisoned baseline.

The production answer (Anodot §3.3, and Uber Argos's median-based updates) is an
**anomaly-aware learning rate**:

```
α_eff = α  if the point is not flagged
α_eff = α · d   if it is flagged        (d ≈ 0.2)

level ← level + α_eff · residual
```

* A **spike** is one point → it gets one damped update (level moves a tiny bit)
  and is forgotten. The spike is *flagged but not absorbed*.
* A **level shift** is *persistent* → it keeps getting flagged at first, but each
  flagged point still applies a (damped) update, and every point updates the
  global level. Within a day the level has climbed to the new baseline, the
  residuals fall back under the threshold, the full learning rate kicks in, and
  the shift is quietly declared "the new normal".

This is why the online detector in the demo flags only the first few hours of
the level shift and then goes quiet, while a frozen baseline (or a
fit-once Holt-Winters forecast) keeps alarming on the shift forever.

![Around the level shift: the online baseline (green) climbs to the new level
within a day and the flags stop, while the frozen baseline (orange) stays put
and never stops being wrong](figures/fig3_adaptation.png)

*Anomaly-aware learning, zoomed into the 5 days around the +12 level shift. The
online baseline steps up to the new level within about a day (flagged points in
red are only the first hours), while a baseline that never updates stays pinned
at the old level. Same detector, one difference: whether the level is allowed to
learn — cautiously — from what it flags.*

---

## 7. Why this is "Tier 1" (the cheap, 150M-series stage)

| Property | Value |
|---|---|
| Per-series state | 168 seasonal floats + 1 level + a 336-float buffer ≈ **~2 KB** |
| Per-point compute | O(1) (level/seasonal update); scale recompute is O(window), can be made periodic/O(1) |
| Online training | Yes — closed-form state updates, **no SGD**, no GPU |
| Batch (daily) | Yes — the seasonal table can be refit daily instead of warmed once |
| Tuning | One knob (`k`); scale and shape are *learned*, not hand-set |
| Sharding | Trivially parallel by series hash (each series is independent state) |

At 150M series, ~2 KB/series ≈ 300 GB of live state — the top of the "bytes to
a few KB" budget in the sibling note's §2 table, and exactly the regime where
you either shard horizontally or spill seasonal tables to disk. This is the
*only* stage that must run on every series; everything heavier (RRCF, a global
model, a multivariate detector) is **Tier 2**, escalated only on the small
fraction of windows that Tier 1 flags.

---

## 8. Trade-offs and honest limitations

* **One seasonal period.** Hour-of-week subsumes daily + weekly, but *not*
  holidays, month-ends, or yearly cycles — those need extra calendar bins.
* **No explicit trend.** A slow drift is absorbed by the global level (fine for
  small drifts); a strong sustained trend would need a Holt-Winters trend term
  (`level + trend·t + seasonal`).
* **Univariate.** The residual is a scalar; correlated anomalies across metrics
  (e.g. CPU↑ *and* memory↑ while traffic is flat) are invisible to Tier 1 and
  are Tier-2's job.
* **Warm-up scale is a slight underestimate.** Fitting medians on a few
  points/bin shaves the residual scale a bit; it self-corrects as the rolling
  buffer fills with live data.
* **The MAD buffer has a (mild) blind spot** for a *sustained* 50/50 mix of two
  regimes — which is exactly why the `level` term must adapt fast enough to
  absorb a shift within a day. If you make `level` too slow, MAD can inflate.

---

## 9. Ready-made libraries

The 168-bin seasonal table and the residual/threshold logic are ~50 lines total,
and hand-rolling them makes the state budget explicit — which is the point at
150M series. But the *expected-value* model is interchangeable, and mature
libraries cover it:

* **statsmodels `ExponentialSmoothing`** — real Holt-Winters (level + seasonal),
  used in the demo as a batch, non-adapting cross-check. Swap it in where you
  want a full ETS forecaster; refit daily for the "daily batch" mode.
* **Salesforce Merlion** — unified framework; its `DefaultDetector` is literally
  `AutoETS + RandomCutForest + z-score` with online updates — a production
  realization of "cheap forecaster + robust scorer".
* **Yahoo EGADS** — the forecaster/detector split (TSM/ADM), designed to scale.
* **VictoriaMetrics `vmanomaly`** — the batteries-included option if your data
  is already in VictoriaMetrics (`zscore_online`, `quantile_online`, MAD,
  `temporal_envelope`); note it's Enterprise-licensed.

The residual + robust-threshold part is so small that even the turnkey systems
expose it as a pluggable "detector" stage rather than something you'd want to
swap a heavyweight library in for.

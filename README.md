# Anomaly Detection Research

Research notes and a runnable **Tier-1** anomaly-detection example for a CPU
metric with daily + weekly seasonality.

## Run the example

```bash
uv run python -m examples.tier1_cpu
```

This generates ~12 weeks of synthetic hourly CPU, warms up a detector on the
first 4 weeks, streams the rest through it point-by-point (online), and writes
`output/tier1_cpu.png` with four panels (series + injected anomalies, learned
seasonal shape, residual vs adaptive threshold, anomaly score).

The figures embedded in the research note are regenerated with:

```bash
uv run python -m examples.make_figures
```

which writes PNGs into `research/figures/` (tracked in git, so the note renders
them wherever the repo is cloned).

## What's here

| Path | What it is |
|---|---|
| `anomaly/tier1.py` | The Tier-1 detector: seasonal residual + robust adaptive threshold |
| `anomaly/synthetic.py` | Synthetic CPU generator (daily + weekly seasonality, spikes, level shift) |
| `examples/tier1_cpu.py` | End-to-end demo with plots + a statsmodels Holt-Winters cross-check |
| `examples/make_figures.py` | Regenerates the figures embedded in the note |
| `research/figures/` | Plots referenced by `tier1-seasonal-residual.md` |
| `research/anomaly-detection-cheap-scalable-online.md` | Background: cheap/online/scalable AD at 10M–150M series |
| `research/tier1-seasonal-residual.md` | **In-depth explanation** of the Tier-1 method and its intuition |
| `research/anomaly-detection-at-scale.md` | Sibling note (different emphasis) |

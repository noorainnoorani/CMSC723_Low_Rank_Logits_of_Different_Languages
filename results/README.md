# Results

Raw `.npy` matrices are gitignored; everything here is small enough to commit and is enough to
redraw the report figures without repeating inference or SVD.

| Directory | Contents |
|---|---|
| `matrices/` | One `<tag>.json` per run: settings, token counts, selected top-k columns |
| `summary_cache/` | Per-run SVD summaries (spectra, fits, low-rank errors) written by `scripts/report/analyze.py` |
| `tables/` | Report table, summaries, correlations, subsampling, tokenization tables |
| `figures/` | Per-protocol spectra, KL curves, α vs. resource level (several are used in the slides) |
| `measurements/`, `precision/` | Auxiliary measurements and the precision check |
| `seed_variability/` | α across sampling seeds at n=300 (CSV, figures, saved spectra `*_sv.npz`) |
| `k_sweep/` | α versus k (1–50) and top-k probability coverage for the n=300 token-window seed runs |
| `tokenization/` | Matrix metadata and summaries for the 23-language step-0 / tokenization set |
| `alpha_refit/` | Before/after α for the 2026-11-13 change to the paper's fit |
| [`reproduction/`](reproduction/README.md) | Reproduction of the paper's spectra and low-rank KL on OLMo-mix (six models) |
| [`reproduction_scaling/`](reproduction_scaling/README.md) | α at 29 nested sizes from the reproduction blocks |
| [`wikipedia_scaling/`](wikipedia_scaling/README.md) | α at 29 nested sizes from one Wikipedia 10K matrix each for English, French, and Chinese |

Run state (`blocks/`, locks, worker files, sampled text) and `scale10k/` stay local.

See the [report](../report/REPORT.md) for interpretation and the [root README](../README.md) for reproduction.

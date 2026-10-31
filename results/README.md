# Results

- `matrices/`: per-run settings and selected tokens; raw `.npy` matrices are gitignored.
- `tables/`: aggregate spectral summaries, correlations, and subsampling results.
- `measurements/` and `precision/`: auxiliary measurements and precision checks.
- `figures/`: per-protocol spectra, approximation errors, and resource comparisons.
- [`reproduction/`](reproduction/README.md): reproduction of the original paper's spectra and low-rank KL on OLMo mix wiki (five of six models; Mamba pending).
- `summary_cache/` and `scale10k/`: gitignored cached analyses and checkpointed runs.

See the [report](../report/REPORT.md) for interpretation and the [root README](../README.md) for reproduction.

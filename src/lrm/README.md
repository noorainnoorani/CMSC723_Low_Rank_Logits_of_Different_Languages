# `lrm` package

- `__init__.py` — Marks this directory as a Python package.
- `analysis.py` — Analyzes matrix spectra, effective ranks, and low-rank approximation errors.
- `checkpoint.py` — Saves resumable matrix checkpoints and computes spectral summaries in blocks.
- `config.py` — Loads experiment settings and defines repository paths.
- `data.py` — Loads multilingual text and samples histories and futures.
- `experiments.py` — Builds matrices and runs groups of experiments.
- `figures.py` — Creates report figures from saved tables and measurements.
- `matrix.py` — Constructs extended logit matrices and selects future-specific top tokens.
- `model.py` — Loads language models and extracts centered next-token logits.
- `reproduction.py` — Samples data and analyzes results for the paper reproduction.
- `runs.py` — Names, labels, and loads saved runs; calculates token-matched ranges.
- `style.py` — Defines shared plotting styles and language colors.
- `weights.py` — Downloads and verifies project-local model weights without modifying the shared Hugging Face cache.

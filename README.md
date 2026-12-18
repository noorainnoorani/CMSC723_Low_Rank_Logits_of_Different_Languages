# Low-Rank Logits Across Languages

UMD CMSC 723 project. Does the low-rank structure of LLM logit matrices (Golowich, Liu & Shetty, 2025,
[arXiv:2510.24966](https://arxiv.org/abs/2510.24966)) differ between languages, and is it stronger
for low-resource languages?

[Proposal](proposal.pdf) · [Final report](final_report.pdf) · [Slides](report/presentation.pdf)

## What is computed

```mermaid
flowchart LR
    A["Sample history/future prompts"] --> B["Build logit matrix<br/>(next-token prediction)"]
    B --> C["SVD"]
    C --> D["Fit singular-value decay<br/>to estimate α"]
```

For a model $M$, histories $H$ and futures $F$, the matrix has one row per history and one column
per (future $f$, token $z$). Here $z$ ranges over the $k$ most likely next tokens after $f$ alone.
The entries are mean-centered logits:

$$
L[z \mid h \circ f] = \log P(z \mid h \circ f) - \frac{1}{|V|} \sum_{z' \in V} \log P(z' \mid h \circ f)
$$

Here $V$ is the model's vocabulary.

Histories and futures follow the paper (App. A.1.1). A random 200-character window is split at
$\ell \sim \mathcal{U}[50, 200]$. The prefix becomes a history and the suffix becomes a future, and both come from
different articles. $\alpha$ is fitted exactly as in the paper.

## Data

Matrix metadata, singular values, fitted summaries, tables and figures are included in the
repository; see [`results/`](results/README.md). Raw matrices and sampled text are not included.
To request them, contact [hibiki-kato](https://github.com/hibiki-kato).

## Quick tutorial

**Pipeline demo:** Build and inspect a 10 × 50 matrix with SmolLM2-135M and hand-written inputs.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/noorainnoorani/CMSC723_Low_Rank_Logits_of_Different_Languages/blob/main/pipe_demo/pipeline_demo.ipynb)

**Full workflow:** Redraw report figures, build an experimental matrix, and run the experiment grid.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/noorainnoorani/CMSC723_Low_Rank_Logits_of_Different_Languages/blob/main/colab.ipynb)

Use uv or conda. The matrix-building example below needs an NVIDIA GPU with about 10 GB of free
memory; with less memory, add `--chunk-tokens 2000` to `build_matrix.py`.

**1. Install.**

```bash
uv sync
```

Alternatively, from the repository root, create and activate a conda environment:

```bash
conda env create -f environment.yml
conda activate logit-rank-multilingual
```

Omit `uv run` below when using the activated conda environment.

**2. Download the models and cache the text.** This puts about 100 MB in `data/` and about 7 GB in
the Hugging Face cache.

```bash
uv run python scripts/prepare.py
```

**3. Build one extended logit matrix.** OLMo-2 1B on Swahili Wikipedia with 300 histories, 300
futures and the top 50 tokens per future takes about 9 minutes on an RTX 5070.

```bash
uv run python scripts/build_matrix.py --model olmo2-1b --lang sw
```

This writes `results/matrices/wikipedia_olmo2-1b_sw_chars50-200_H300_F300_k50_s0.{npz,json}`.

**4. Measure its singular-value decay.**

```python
from lrm.arrays import load_array
from lrm.analysis import fit_power_law, normalized_sv

M = load_array("results/matrices/wikipedia_olmo2-1b_sw_chars50-200_H300_F300_k50_s0.npz")  # 300 x 15000
alpha, _, _ = fit_power_law(normalized_sv(M))  # sigma_i ~ i^-alpha; larger alpha = closer to low rank
print(f"alpha = {alpha:.3f}")                  # 0.549
```

**5. Reproduce everything.** Finished runs are skipped, so every step can be re-run safely.

```bash
uv run python scripts/run_matrices.py   # original 72 pilot matrices (or select stages)
uv run python scripts/run_scale.py --list  # inspect the 96 added scale/model-size runs
# Start run_scale.py workers on available GPUs to build unfinished added runs.
scripts/run_measurements.sh             # hidden-state geometry, competence, tokenizer coverage (CPU)
scripts/make_report.sh                  # reuse summaries + existing uncertainty, build report (CPU)
# Optional expensive sweep: scripts/make_report.sh --refresh-subsamples
```

The experiment grid (models, languages, n, k, seeds) lives in `configs/experiments.yaml`.

## Repository layout

| Path | Contents |
|---|---|
| [`report/`](report/REPORT.md) | Results, methods, slides and figures |
| [`configs/`](configs/) | Experiment grid and language resource proxies |
| [`src/lrm/`](src/lrm/) | Sampling, matrix construction and analysis |
| [`scripts/`](scripts/README.md) | Experiment, measurement and report commands |
| [`results/`](results/README.md) | Committed metadata, spectral summaries, tables and figures |

## Final report figures

The final report uses the saved five-seed medians in `results/tables/tokenization.csv`.
To regenerate Figures 6 and 7 without model inference:

```bash
uv run python scripts/report/fig_resources_trained_alpha.py
uv run python scripts/report/fig_tokenization_step0.py
```

The PDF and PNG files are written to `results/figures/`. Figure 6 shows trained α
against Common Crawl share. Figure 7 places the trained/step-0 comparison above
byte fragmentation.

## Matrix storage

`results/summary_cache/` contains committed singular values and other SVD summaries
per run, so spectra and fits can be reused without the raw matrices.

To preview or resume conversion of existing arrays on node-c:

```bash
python3 scripts/compress_matrices.py results
python3 scripts/compress_matrices.py results --apply --workers 8
```

Each archive contains the original NPY bytes as `array.npy`. The converter reads
them back, verifies SHA-256 and fsyncs the verification journal before deleting
the unchanged source. Existing conflicting archives and active writer locks
leave the source untouched. Progress is recorded under `logs/npz-conversion/`;
rerunning the same command processes only remaining NPY files.

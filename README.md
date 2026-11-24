# Low-Rank Logits Across Languages

CMSC 723 project. Does the low-rank structure of LLM logit matrices (Golowich, Liu & Shetty, 2025,
[arXiv:2510.24966](https://arxiv.org/abs/2510.24966)) differ between languages, and is it stronger
for low-resource languages?

**Completed results (168 matrices):** [report/REPORT.md](report/REPORT.md)
updated 2026-10-24. The grid includes n=2000 Wikipedia matrices,
OLMo-2 7B and Qwen3-8B-Base, and the OLMo-2 1B step-0 baseline.
The report defines the matrix and experimental methods; numerical and implementation details
are in the [appendix](report/APPENDIX.md).

**Presentation:** [slides (PDF)](report/presentation.pdf) · [Marp source](report/presentation.md) ·
[slide build instructions](report/README.md).

- **English has the smallest raw α in all four trained models at n=2000 under the token-window
  protocol.** The gap shrinks relative to the pilot; centered α can give a different ordering.
- **Telugu and Khmer already have large α before training.** The result is consistent with an input
  and tokenizer contribution and does not identify scarce training data as its sole cause.
- **A graded resource-to-rank law is not established.** Results depend on model, size, protocol and
  metric. The report includes the nominal Qwen3-8B correlation and its multiple-testing limitation.
- **All 168 spectral summaries are complete.** n=2000 results are point estimates; stored subsample
  SDs belong only to the original 72 pilot runs.

## Experiment workflow

The following pseudocode summarizes the pipeline; it is not executable Python:

```text
for each model, language, protocol, size, seed in the experiment grid:
    model = load_checkpoint(model)
    histories, futures = sample_data(language, protocol, seed)   # src/lrm/data.py
    matrix = build_matrix(model, histories, futures, k=50)      # src/lrm/matrix.py
    save(matrix, settings, selected_tokens)
    summarize_spectrum_and_approximation(matrix)                # src/lrm/analysis.py

run_auxiliary_measurements()
compare_conditions_and_generate_figures()
```

Matrix construction is orchestrated by `scripts/build_matrix.py` and `src/lrm/experiments.py`;
analysis and report generation run separately. The tutorial below shows the actual commands.

## Quick tutorial

For a small local walkthrough, see [`pipe_demo/pipeline_demo.ipynb`](pipe_demo/pipeline_demo.ipynb).
It uses SmolLM2-135M and ten hand-written histories/futures to build and inspect a 10 × 50 matrix
with the project's `lrm` functions; it does not download the experiment datasets.

**On Google Colab:** open [`colab.ipynb`](colab.ipynb) via
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/noorainnoorani/CMSC723_Low_Rank_Logits_of_Different_Languages/blob/main/colab.ipynb).
Colab asks to authorize GitHub because the repository is private. The notebook clones the repository,
installs it, redraws the report figures, and walks through one matrix step by step. The steps below
are the same workflow on your own machine.


You need [uv](https://docs.astral.sh/uv/) or conda, and an NVIDIA GPU with about 10 GB of free memory. With
less memory, add `--chunk-tokens 2000` to `build_matrix.py`.

**1. Install.**

```bash
uv sync
```

Alternatively, from the repository root, create and activate a conda environment:

```bash
conda env create -f environment.yml
conda activate logit-rank-multilingual
```

The conda environment uses Python 3.12 and the CUDA 12.8 PyTorch wheel. It installs the project
dependencies from `pyproject.toml`; it does not use `uv.lock`, so versions may differ from uv.
For the Python commands below, omit `uv run` when using the activated conda environment.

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

**Optional: UMD Math HPC.** If you have an account, `scripts/sync_hpc.sh` syncs the repository with
`/export/$USER/CMSC723` on the three GPU nodes. It uses unison and needs unison ≥ 2.52 on both sides.

```bash
scripts/sync_hpc.sh push all     # first copy (rsync)
scripts/sync_hpc.sh sync node-a  # two-way sync of code and analysis results
```

The script asks for your HPC user name once, or reads it from `MATHHPC_USER`. It uses your SSH keys
if they work; otherwise it asks for the password once and keeps it in memory only. `.git`, `.venv`
and `logs/` are not synced. `data/`, all `*.npy` and `*.npz` files, `results/matrices/`,
`results/reproduction/*/blocks/`, `results/reproduction/samples.json`, `results/scale10k/`, and
Wikipedia scaling blocks and sampled text are excluded in every mode (`sync`, `resync`, `push`, `pull`). Analysis JSON
and figures outside the excluded directories, including `results/summary_cache/`, still sync. Fetch
raw matrices separately if needed.

After stopping any sync process started with the old script, you can delete local `.npy` files
without propagating those deletions through this updated script. Unison ignores these paths even
if they were previously synced. Rsync exclusions protect remote copies from `push --delete`.
Ordinary code and JSON deletions still sync. Delete only matrix files or the explicitly excluded
directories above: Unison child ignores do not protect against deleting an ancestor such as
`results/` or `results/reproduction/` wholesale.
Do not use an old copy of the script, a separate Unison profile, or rsync with `--delete-excluded`
for this cleanup. `.gitignore` alone does not protect files from synchronization.

Large artifacts belong inside the node-c checkout at `/export/hibiki/CMSC723`,
under their existing `data/` and `results/` paths. They are not organized by date.
Numeric arrays are stored as losslessly compressed `.npz` files. Use
`lrm.arrays.load_array`, `save_array`, `array_exists` and `array_files` rather
than testing only `.npy` filenames; these helpers also accept legacy NPY files.
Read-only mmap requests stream an archive into a temporary NPY inside
`.npy-cache/` (or `LRM_ARRAY_TMPDIR`), map it, then unlink its temporary name.
The backing file is released with the last mapped array/view. Writable
checkpoints restore `matrix.partial.npy` while running and return to
`matrix.partial.npz` on a clean stop, preserving `progress.json` and signatures.
Keep matrices together with their matching JSON metadata, sampled inputs and
checkpoint progress. Git exclusions and the sync exclusions above keep these
artifacts on node-c. `.artifact-migration/` is also excluded from Git and sync;
it holds temporary transfer files and verification manifests, not a separate
permanent data store. Before removing another node's copy, read back the node-c
file and verify its SHA-256, then check the source hash again and remove only
that exact file. Local analysis and checkpoint resumption require retrieving
the relevant data from node-c.

## What is computed

For a model `M`, histories `H` and futures `F`, the matrix has one row per history and one column
per (future `f`, token `z`). Here `z` ranges over the `k` most likely next tokens after `f` alone.
The entries are mean-centered logits:

```
L[z | h∘f] = log P(z | h∘f) − mean_{z' in vocab} log P(z' | h∘f)
```

Histories and futures follow the paper (App. A.1.1). A random 200-character window is split at
`l ~ U[50, 200]`. The prefix becomes a history and the suffix becomes a future, and both come from
different articles. α is fitted exactly as in the paper.

The length protocols used in the report:

| protocol | lengths | flag |
|---|---|---|
| char (paper) | 50–200 characters in every language | default |
| token window | 12–48 tokens of the model's tokenizer | `--units tokens --l-min 12 --l-max 48` |
| char, token-matched | character range rescaled so mean tokens match English | `--match-tokens-to en` |
| PolyMath (parallel) | the same questions in every language, cut at the same relative position | `--source polymath` |
| untrained | any of the above with OLMo-2 at step 0 | `--model olmo2-1b@stage1-step0-tokens0B` |

## Notes

- The original 72 runs use fp32; the 96 added runs use bf16. Stored arrays are float32, and SVD
  uses float64. A small fixed-column precision check supports bf16 for α; see report S1.
- Four trained models and the OLMo-2 1B step-0 checkpoint were run. The 7–8B runs use bf16.
  Other model families and a Qwen untrained baseline are not part of this grid.
- Tested with Python 3.12, PyTorch 2.11 (CUDA 12.8) and transformers 5.19.

## Repository layout

```
README.md                overview and tutorial
colab.ipynb              the whole workflow as a notebook (Colab or local)
pipe_demo/               small local walkthrough: SmolLM2-135M, one 10 x 50 matrix
proposal.pdf             the project proposal
meeting/                 meeting notes
report/
  REPORT.md              results, interpretation, limitations, next steps
  APPENDIX.md            sampling rules, matrix construction, SVD, metrics, and uncertainty
  presentation.md/.pdf   Marp presentation source and generated PDF
  figures/               main/, supp/ and presentation/ figures
configs/
  experiments.yaml       the experiment grid: models, languages, n, k, seeds, token window
  languages.yaml         per-language resource proxies (Wikipedia size, Common Crawl share)
src/lrm/                 library
  config.py              paths and the loaded experiment grid
  experiments.py         build one run; the experiment grid as named stages
  data.py                sampling of histories/futures (Wikipedia, PolyMath); reads the data/ cache
  model.py               model loading, mean-centered logits, KV-cache sharing across futures
  matrix.py              extended logit matrix construction
  analysis.py            singular values, power-law fit, effective rank, low-rank KL, subsampling
  runs.py                run naming, protocol labels, token-matched length ranges
  figures.py             main report figures, drawn from the committed tables
  style.py               shared figure colors and style
scripts/                 build, measurement, report and HPC scripts, grouped in scripts/README.md
verification/            CPU checks that the pipeline computes what the report describes
tests/                   unit tests for the fit and the experiment runners
results/                 committed summaries, tables and figures; see results/README.md
```

Tests run on CPU without downloads:

```bash
uv run python -m unittest verification/test_verification.py
uv run python -m unittest discover -s tests
```

Run tags encode every setting that distinguishes runs, for example
`wikipedia_olmo2-1b_te_chars7-29_H300_F300_k50_s0` (model, language, length protocol, sizes, seed).

`data/`, `logs/`, raw `*.npy`/`*.npz` arrays, `.array-locks/` and `.npy-cache/` are gitignored. Arrays can be
rebuilt with `prepare.py`, `run_matrices.py`, and `run_scale.py`. `results/summary_cache/` (singular
values and other SVD summaries per run, about 7 MB) is committed, so spectra and fits can be
reused without the raw matrices.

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

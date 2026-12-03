# Scripts

Run everything from the repository root with `uv run python scripts/...` (or the `.sh` files
directly). See the [root README](../README.md) for setup and the tutorial. Finished runs are
skipped, so build scripts can be re-run safely.

Numeric arrays are saved as compressed NPZ; legacy NPY remains readable. Array
discovery and completion checks recognize both extensions.
`compress_matrices.py results` previews legacy arrays; add `--apply --workers 8` on node-c to convert
or resume. Original NPY bytes are verified after decompression before deletion.
`logs/npz-conversion/converted.jsonl` records every verification and conversion.
Writable checkpoints temporarily restore NPY for mmap and compress on clean
close. Read-only analyses use temporary mappings with no persistent raw cache.

## Main grid (168 matrices)

| Script | Purpose |
|---|---|
| `prepare.py` | Download model weights; cache the Wikipedia and PolyMath text in `data/` |
| `build_matrix.py` | Build one matrix (CLI for `lrm.experiments.build`) |
| `run_matrices.py` | The 72 pilot matrices of `configs/experiments.yaml`, by stage |
| `run_scale.py` | The 96 added n=2000 / model-size runs, shared by several GPU workers |
| `run_measurements.sh`, `measure/` | Hidden-state geometry, competence, parallel bits, token diversity, tokenizer stats, precision check (CPU is enough) |
| `make_report.sh`, `report/analyze.py`, `report/report_figs.py`, `report/supplementary.py` | Summaries, report table, main and supplementary figures (no GPU) |
| `report/subsample_ci.py`, `report/refit_subsample.py` | Submatrix uncertainty for the pilot runs |

## Sampling-seed variability (n=300)

| Script | Purpose |
|---|---|
| `seed_variability.py` | Fixed-48-token or token-window matrices over many seeds |
| `run_seed_variability_gpu.sh`, `run_seed_variability_extra.sh` | Distribute seed runs over GPUs; extra languages |
| `plot_basic_seed_variability.py`, `refit_seed_csv.py` | Plot and refit α from saved spectra (`*_sv.npz`) |
| `report/language_subset_sensitivity.py` | Compare cross-language statistics with and without am, lo and zu; inputs are preserved |
| `char_seeds.py`, `fit_control_seeds.py` | Controls for the token-window seeds (seeds 0–9, 23 languages): OLMo-2 1B with the paper character split, and Qwen3-0.6B-Base with the 12–48-token window (`seed_variability.py --model qwen3-0.6b --l-min 12`); α fits |

## k and top-k coverage (n=300 token windows)

| Script | Purpose |
|---|---|
| `k_sweep/k_sweep_n300.py` | α for k=1–50 from the saved k=50 matrices (first k columns of each future; CPU) |
| `k_sweep/export_futures.py`, `k_sweep/topk_coverage.py` | Probability covered by the top-k next tokens of each future, and its entropy (GPU) |

## Before training and tokenization (Result 3)

| Script | Purpose |
|---|---|
| `run_extra_langs.py` | Token-window matrices for the 23-language tokenization set (`results/tokenization/`) |
| `report/tokenization.py`, `report/tokenization_examples.py` | Step-0 vs. trained α against tokenizer and resource proxies; tokenizer examples |
| `report/fig_step0_*.py`, `report/fig_result9_gain.py`, `report/fig_training_delta_cc.py` | Step-0 and training-gain figures |
| `report/common_crawl_linear.py` | Linear-axis Common Crawl comparisons for the slides |
| `plot_singular_values.py` | Overlay singular-value spectra (n=300 vs. n=2000 slide) |

## Paper reproduction and matrix-size scaling (Result 2)

| Script | Purpose |
|---|---|
| `run_reproduction.py`, `start_reproduction.sh` | Reproduction of Golowich et al. (2025) on OLMo-mix, |H| = |F| = 10⁴ ([notes](../results/reproduction/README.md)) |
| `run_reproduction_scaling.py`, `start_reproduction_scaling.sh`, `sync_reproduction_scaling.sh` | CPU reanalysis of the reproduction blocks at 29 nested sizes ([notes](../results/reproduction_scaling/README.md)) |
| `run_wikipedia_scaling.py`, `start_wikipedia_scaling.sh`, `wikipedia_scaling_status.py`, `sync_wikipedia_scaling.sh` | One Wikipedia 10K matrix, α at 29 nested sizes ([notes](../results/wikipedia_scaling/README.md)) |
| `report/plot_reproduction.py`, `report/plot_reproduction_scaling.py`, `report/plot_wikipedia_scaling.py` | Reproduction and scaling figures (`plot_wikipedia_scaling.py --compare en fr zh` overlays languages) |
| `run_checkpointed_scale.py`, `start_scale_tmux.sh`, `scale_tmux_worker.sh`, `scale.tmux.conf`, `prepare_scale_model.py`, `scale_status.py` | Earlier checkpointed English n=5000 run (`results/scale10k/`, gitignored) |

## α-fit change (2026-11-13) and HPC

| Script | Purpose |
|---|---|
| `report/refit_alpha_cache.py`, `report/refit_pilot_notes.py`, `report/alpha_fit_comparison.py` | Refit stored results with the paper's fit (App. A.1.1); before/after table in `results/alpha_refit/` |
| `sync_hpc.sh` | Two-way sync with the UMD Math HPC GPU nodes |

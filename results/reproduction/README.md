# Reproduction of the original paper

English wiki experiment for Golowich, Liu and Shetty (2025), Section 3 / Appendix A.1
([paper](https://arxiv.org/html/2510.24966v1)), separate from the 168-matrix multilingual grid.
All six models have completed analyses.

![Completed full matrices](../figures/reproduction_models.png)

## Results

Full matrices have 10,000 histories × (9,929 futures × 50 candidates). KL is in nats, averaged over
history/future pairs after renormalizing over each future's 50 candidates. The baseline uses the
future-only distribution, independent of the history. Values below come from `<model>/analysis.json`.

| Model | Paper α | α, paper fit | α, repository fit | KL r=10 | KL r=100 | KL r=500 | Future-only baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OLMo-2 1B | 0.561 | 0.526 | 0.568 | 0.251 | 0.134 | 0.084 | 0.601 |
| OLMo-2 1B, step 0 | 0.374 | 0.359 | 0.403 | 0.327 | 0.242 | 0.146 | 0.396 |
| Llama-3.2 1B | 0.573 | 0.528 | 0.568 | 0.198 | 0.108 | 0.070 | 0.521 |
| Gemma-3 1B | 0.565 | 0.519 | 0.563 | 0.211 | 0.110 | 0.071 | 0.544 |
| Mamba 1.4B | 0.563 | 0.527 | 0.571 | 0.220 | 0.112 | 0.068 | 0.603 |
| OLMo-2 7B | 0.536 | 0.511 | 0.548 | 0.268 | 0.158 | 0.106 | 0.665 |

The paper-style fit drops the largest singular value and renumbers the rest from 1. The repository
fit retains the original indices and also drops the smallest value. Both are saved; their different
exponents do not establish which convention the paper's code used. Across all five sizes and six models,
exact truncated SVD and randomized `torch.svd_lowrank` KL differ by at most 0.0047 nats.

![OLMo-2 1B downsizing](../figures/reproduction_olmo1b.png)

Downsized matrices are nested leading submatrices, with both history and future counts divided by
√factor and rounded down, for factors 2, 4, 8 and 16. There is one seed and no uncertainty estimate.
The quantitative differences from the paper remain unresolved.

## Reproduce the recorded computation

From the repository root, using the locked environment and an NVIDIA GPU:

```bash
uv sync --frozen
# Use a new destination so existing analyses are not skipped or overwritten.
export LRM_REPRO_OUT="$PWD/results/reproduction-rerun"
uv run --frozen python scripts/run_reproduction.py --prepare-only --n 10000 --seed 0
printf 'cafe9de2fe59f8cf02c47e723001f2aeda5f58e31bec2215fdb4fcdad736c480  %s\n' \
  "$LRM_REPRO_OUT/samples.json" | sha256sum --check
# Proceed with the matrix calculation only if the hash matches.
CUDA_VISIBLE_DEVICES=0 uv run --frozen python scripts/run_reproduction.py \
  --models olmo1b olmo1b-ckpt0 llama1b gemma1b olmo7b --precision bf16 \
  --n 10000 --seed 0 --k 50 --block-rows 250 --chunk-tokens 12000 --max-chunk 256
uv run --frozen python scripts/report/plot_reproduction.py
```

The worker uses the original calculation in [`lrm.reproduction`](../../src/lrm/reproduction.py):

- Sample 20,000 distinct documents of at least 200 characters from the two `wiki` files of
  `allenai/olmo-mix-1124`, using `numpy.random.default_rng(0)`. The first half supplies histories,
  the second futures. Python's `random.Random(0)` draws each window start and cut in [50, 200].
  Only the history cut moves to the nearest whitespace; futures use the unrounded cut.
  Dropping 71 empty futures leaves 9,929. The dataset revision was not recorded in the original
  run; the sample hash above is the check that resampling produced the same input.
- Load the model commits fixed in `MODEL_COMMITS`, matching each recorded `run.json`. Tokenizers
  use those commits too; step 0 uses the trained OLMo-2 1B tokenizer, as the original run did.
  Tokenize histories and futures separately and use the tokenizer's default prefix.
- Select the top 50 tokens from each future alone; compute vocabulary-mean-centered logits for
  every history/future pair. Forward passes use bf16 and TF32 is disabled. Row blocks store float32.
- Accumulate the Gram matrix and diagonalize in float64; divide singular values by √(#entries).
  Measure KL at ranks 1, 2, 5, 10, 20, 50, 100, 200 and 500 using both Gram eigenvectors and
  `torch.svd_lowrank(q=500, niter=2, seed=0)`.

The same worker handles checkpoints and automatically analyzes completed matrices. Existing completed
analyses are skipped. Model loading rejects changed samples, precision, k or block size on resume.
`LRM_REPRO_OUT` selects inputs for plotting too; figures go to the repository's `results/figures/`.
To redraw only the committed results, unset `LRM_REPRO_OUT` and run the plot command above.

Mamba uses float32 parameters, FP16 backbone autocast, a float32 output head and Hub kernels v4,
as recorded in `mamba1.4b/run.json`. Its actual inference command is:

```bash
uv sync --frozen --extra mamba
CUDA_VISIBLE_DEVICES=0 USE_HUB_KERNELS=1 uv run --frozen --extra mamba \
  python scripts/run_reproduction.py --worker local --models mamba1.4b \
  --precision fp32-fp16 --max-chunk 32 --chunk-tokens 12000 --checkpoint-seconds 300
```

Use the same sample hash as above. The first kernel load requires network access. Mamba's results are in
the table above; mixed precision's effect on these metrics has not been evaluated.

`run.json` records the model commit, sample hash, prefix and token lengths. `analysis.json` stores
both fits, spectra and KL curves for every size. `samples.json`, `topk.npz`, `topk_vals.npz` and
`blocks/` are gitignored; rebuilding each full matrix needs about 20 GB of disk. Analysis uses a
resident GPU matrix if it fits, otherwise streams columns. Randomized SVD records `null` if its
allocation fails; the recorded six-model analyses contain this calculation. Hardware and batching
can affect floating-point results; input identity alone does not promise bitwise agreement.

Raw numeric arrays are compressed NPZ in the node-c checkout. Readers accept
legacy NPY paths too. Active checkpoints use a writable temporary NPY and
compress it on close; progress and input signatures are unchanged.

---
title: "Does the Dimensionality of LLM Output Behavior Differ Across Languages?"
subtitle: "Completed experiment grid: 168 matrices, including n = 2000 and 7–8B models"
date: "2026-10-24"
---

# Summary

We completed all **168 matrices** in the configured experiment grid: four trained models,
one untrained OLMo checkpoint, six Wikipedia languages, and seven parallel PolyMath languages.
The project extends the logit-matrix construction of
[Golowich, Liu and Shetty (2025)](https://arxiv.org/abs/2510.24966).
The question is whether lower-resource languages have more nearly low-rank output behavior.
Our main spectral statistic is the fitted singular-value decay exponent α; a larger α denotes
faster decay. It is a descriptive statistic, not an intrinsic dimension estimate on its own.

The completed results revise the pilot interpretation:

1. **The English gap survives at larger n, but becomes smaller.** At n=2000 under the token-window
   protocol, English has the smallest raw α in all four trained models. The gap to the next
   language is 0.061 for OLMo-2 1B, 0.051 for OLMo-2 7B, 0.013 for Qwen3-0.6B, and 0.025 for
   Qwen3-8B. These are point-estimate differences, without new subsampling SDs at n=2000.
2. **The large te/km exponent is not evidence that training scarcity alone caused it.** Both
   languages already have large α in the untrained OLMo checkpoint, at n=2000 and under both
   character and token controls. This is consistent with tokenizer/input structure contributing
   to the effect; the experiment does not identify a tokenizer-only causal effect.
3. **There is no general monotone resource-to-rank law in this grid.** Raw α, centered α, effective
   rank, and restricted KL give different orderings. A nominal resource correlation for Qwen3-8B
   is exploratory. Larger models generally have slower decay and higher centered effective rank,
   but this is a comparison of trained checkpoints, not a controlled parameter-count intervention.

The earlier n=300 pilot remains useful for seed variation and auxiliary measurements. It is no
longer the sole basis for the main conclusions.

# Setup and analysis

## Completed grid

| component | coverage |
|---|---|
| Trained checkpoints | `allenai/OLMo-2-0425-1B`, `allenai/OLMo-2-1124-7B`, `Qwen/Qwen3-0.6B-Base`, `Qwen/Qwen3-8B-Base` |
| Untrained checkpoint | OLMo-2 1B at `stage1-step0-tokens0B` |
| Wikipedia | 20231101 snapshot; en, zh, ja, sw, km, te |
| PolyMath | en, zh, ja, th, bn, sw, te; shared problem IDs and relative split positions |
| k | 50 selected next tokens per future |
| Seed replication | three seeds for OLMo-2 1B token-window runs at n=300; otherwise seed 0 |

| histories = futures | matrix shape | number of matrices | forward-pass precision |
|---|---|---|---|
| 250, PolyMath | 250 × 12,500 | 28 | 14 fp32, 14 bf16 |
| 300, Wikipedia | 300 × 15,000 | 82 | 58 fp32, 24 bf16 |
| 2000, Wikipedia | 2000 × 100,000 | 58 | bf16 |
| **Total** | | **168** | **72 fp32, 96 bf16** |

The 7–8B models have character and token protocols at n=300, and token-window runs at n=2000.
The small models additionally have character and token-matched runs at n=2000. The untrained
baseline covers the character and token-window protocols at both sizes. All stored matrices are
float32 arrays; SVD and spectral fitting use float64, independently of forward-pass precision.

## What is measured

For each history h and future f, we store the next-token logit after their concatenation, minus
its vocabulary mean. Columns retain the top 50 tokens selected from f alone, independently of h.
The resulting matrix has n histories and 50n columns. Singular values are divided by the square
root of the number of entries. We fit log singular values using an intercept, log(i/n), and
log((n−i)/n), excluding the first and last singular values, with weighted squared error 1/i.
The negative coefficient on log(i/n) is α. A second calculation subtracts each column's history
mean before SVD and is labeled **centered** throughout.

We also report entropy-based effective rank, the ranks needed for 90% and 99% centered spectral
energy, and KL after a best rank-r **Frobenius** approximation. The latter KL is computed after
softmax over the 50 retained tokens for each future; it is in nats and is **not** full-vocabulary
KL or a KL-optimal low-rank fit. Each summary also contains leading submatrix fits with 2, 4,
and 8 times fewer entries.

Length controls are:

- **char (paper):** a random 200-character window split at a sampled 50–200-character position,
  with boundary snapping where applicable; empty futures are discarded.
- **token window:** the analogous 12–48-token window using each model's tokenizer; token boundaries
  need not coincide with character boundaries.
- **char, token-matched:** rescale the character range using the English token-per-character
  reference, retaining character-aligned splits. This targets comparable *mean* token length,
  not identical sample lengths or contents.
- **PolyMath:** shared problems and split fractions across languages, with disjoint histories and
  futures. This controls content better than independent Wikipedia samples.

English's token-matched reference is the existing English character matrix. We reuse it for
presentation, giving 172 report-table rows from 168 actual matrices; those four reused rows are
marked explicitly and are not independent observations.

# Results

## 1. Length controls at n=2000

![Raw α under the length protocols for the small models, n=2000, seed 0. These are point estimates; n=300 subsampling SDs are not reused.](figures/main/fig1_alpha_by_protocol.png)


| model | protocol | en | zh | ja | sw | km | te |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo-2 1B | char (paper) | 0.527 | 0.596 | 0.570 | 0.574 | 0.632 | 0.676 |
| OLMo-2 1B | token window | 0.521 | 0.601 | 0.591 | 0.582 | 0.595 | 0.583 |
| OLMo-2 1B | char, token-matched | 0.527 | 0.605 | 0.601 | 0.593 | 0.654 | 0.628 |
| Qwen3-0.6B | char (paper) | 0.557 | 0.594 | 0.571 | 0.558 | 0.595 | 0.613 |
| Qwen3-0.6B | token window | 0.553 | 0.603 | 0.577 | 0.570 | 0.566 | 0.566 |
| Qwen3-0.6B | char, token-matched | 0.557 | 0.601 | 0.580 | 0.574 | 0.611 | 0.616 |


Under the character protocol, OLMo's α ranges from 0.527 (en) to 0.676 (te). Equalizing token
budgets reduces this range to 0.080, with the five non-English values within 0.019 of one another.
For Qwen3-0.6B the token-window range is 0.050. Character alignment still matters: the token-matched
control does not eliminate the te/km differences, and its ranking is not interchangeable with
the token-window ranking. Thus length controls reduce a confound rather than establishing a
resource-level explanation.

## 2. Matrix size and model size

![Left: token-window results at n=300 and n=2000 for the small models. Right: all four trained models at n=2000. Point estimates throughout.](figures/main/fig4_scale_and_model_size.png)


| model | protocol | en | zh | ja | sw | km | te |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo-2 1B | token window | 0.521 | 0.601 | 0.591 | 0.582 | 0.595 | 0.583 |
| OLMo-2 7B | token window | 0.494 | 0.586 | 0.550 | 0.545 | 0.573 | 0.549 |
| Qwen3-0.6B | token window | 0.553 | 0.603 | 0.577 | 0.570 | 0.566 | 0.566 |
| Qwen3-8B | token window | 0.495 | 0.545 | 0.520 | 0.523 | 0.568 | 0.560 |


For OLMo-2 1B, the token-window language range falls from 0.136 at n=300 to 0.080 at n=2000;
for Qwen3-0.6B it falls from 0.096 to 0.050. English's α increases from 0.459 to 0.521 for OLMo
and from 0.477 to 0.553 for Qwen. The pilot overstated part of the cross-language contrast.
This is not a pure n ablation: pilot and scale-up runs also differ in forward-pass precision,
column selection, and sampled sets. The small precision check below supports bf16 for α, but
does not remove those design differences.

At n=2000, OLMo-2 7B has lower raw α than OLMo-2 1B in all six languages. Qwen3-8B has lower α
than Qwen3-0.6B in five languages; Khmer is the exception (0.568 vs. 0.566). Centered effective
rank increases in every language in both model-family comparisons. The n=300 Qwen token-window
results do not show a uniform decrease with model size, so the model-size observation depends
on scale and metric. Differences in training and checkpoint design prevent a parameter-count-only
causal interpretation.

## 3. What is present before training?

![OLMo-2 1B trained and step-0 checkpoints under both controls, n=2000.](figures/main/fig5_training_baseline.png)


| model | protocol | en | zh | ja | sw | km | te |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo-2 1B, step 0 | char (paper) · untrained | 0.322 | 0.337 | 0.346 | 0.328 | 0.573 | 0.611 |
| OLMo-2 1B, step 0 | token window · untrained | 0.342 | 0.293 | 0.312 | 0.328 | 0.513 | 0.562 |


At step 0, te/km remain separated from en/zh/ja/sw. Under the token window the trained-minus-step-0
α differences are:


| en | zh | ja | sw | km | te |
| --- | --- | --- | --- | --- | --- |
| 0.179 | 0.307 | 0.279 | 0.253 | 0.082 | 0.020 |


Training changes te/km much less than zh/ja/sw. These differences are descriptive changes in fitted
exponents, not an additive decomposition of a causal training effect. The stored pilot input
statistics provide a plausible mechanism: OLMo uses 5,136 distinct token types for English versus
1,106 for Khmer and 492 for Telugu, and 244 distinct future-final tokens versus 68 and 57.
Repeated token patterns can constrain the logit spectrum before learning. The untrained checkpoint
also includes the architecture, initialization, tokenizer, and sampling protocol, so it does not
isolate which of these mechanisms is responsible.

## 4. Centering and operational approximation matter


| model | statistic | en | zh | ja | sw | km | te |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo-2 1B | raw α | 0.521 | 0.601 | 0.591 | 0.582 | 0.595 | 0.583 |
| OLMo-2 1B | centered α | 0.516 | 0.560 | 0.568 | 0.524 | 0.551 | 0.541 |
| OLMo-2 7B | raw α | 0.494 | 0.586 | 0.550 | 0.545 | 0.573 | 0.549 |
| OLMo-2 7B | centered α | 0.487 | 0.539 | 0.524 | 0.494 | 0.546 | 0.519 |
| Qwen3-0.6B | raw α | 0.553 | 0.603 | 0.577 | 0.570 | 0.566 | 0.566 |
| Qwen3-0.6B | centered α | 0.540 | 0.579 | 0.559 | 0.512 | 0.533 | 0.544 |
| Qwen3-8B | raw α | 0.495 | 0.545 | 0.520 | 0.523 | 0.568 | 0.560 |
| Qwen3-8B | centered α | 0.466 | 0.508 | 0.483 | 0.473 | 0.499 | 0.489 |


English has the largest centered effective rank in each model, but it does not have the smallest
centered α in Qwen3-0.6B: Swahili's 0.512 is below English's 0.540. Centering also reduces the
nearest-English gap in the other models. A raw exponent ordering cannot be read as a universal
ordering of every notion of behavioral dimension.

![Centered effective rank divided by n, and rank-10 restricted KL; all four models at n=2000.](figures/main/fig6_rank_and_kl.png)

Across these 24 matrices, the first singular value accounts for
98.77%–99.73% of raw squared spectral mass.
After centering, effective rank is 65.9%–82.5% of n;
90%-energy ranks range from 441 to 1098, and 99%-energy ranks from
1555 to 1865. Rank-10 restricted KL ranges from
0.059 to 0.296 nats. Much of the raw energy is history-independent, while the
remaining history-dependent component still has substantial dimension. α and raw energy capture
different aspects of compressibility; neither makes small-rank approximation loss negligible.

## 5. Resource proxies: exploratory correlations

The following Spearman correlations use raw α and log Common Crawl language share, holding
model, protocol, and n=2000 fixed. The share is the project's configured corpus snapshot,
not a measurement of each model's training mixture. Token-matched correlations use the five
actual non-English matrices, without inserting the reused English reference.


| model | protocol | languages | ρ | p (uncorrected) |
| --- | --- | --- | --- | --- |
| OLMo-2 1B | char (paper) | 6 | -0.714 | 0.111 |
| Qwen3-0.6B | char (paper) | 6 | -0.543 | 0.266 |
| OLMo-2 1B | char, token-matched | 5 | -0.400 | 0.505 |
| Qwen3-0.6B | char, token-matched | 5 | -0.200 | 0.747 |
| OLMo-2 1B | token window | 6 | -0.314 | 0.544 |
| OLMo-2 7B | token window | 6 | -0.314 | 0.544 |
| Qwen3-0.6B | token window | 6 | 0.029 | 0.957 |
| Qwen3-8B | token window | 6 | -0.829 | 0.042 |


Qwen3-8B token-window α has a nominal p=0.042; the other rows above exceed 0.05. This is an
exploratory exception, not evidence for a general gradient: the full output contains 104
model/protocol/size/metric tests, these p-values are unadjusted, and languages are a small,
selected set. The pilot's stronger claims about a graded resource effect are not supported
uniformly by the completed grid.

## 6. Parallel content and the retained pilot measurements

**PolyMath, n=250, raw α**


| model | protocol | en | zh | ja | th | bn | te | sw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo-2 1B | PolyMath (parallel) | 0.630 | 0.675 | 0.672 | 0.658 | 0.731 | 0.765 | 0.684 |
| OLMo-2 7B | PolyMath (parallel) | 0.609 | 0.646 | 0.647 | 0.639 | 0.675 | 0.692 | 0.637 |
| Qwen3-0.6B | PolyMath (parallel) | 0.606 | 0.620 | 0.641 | 0.604 | 0.700 | 0.666 | 0.609 |
| Qwen3-8B | PolyMath (parallel) | 0.507 | 0.587 | 0.535 | 0.596 | 0.576 | 0.539 | 0.529 |


English is lowest for both OLMo models and Qwen3-8B; for Qwen3-0.6B, Thai is slightly lower
(0.604 vs. 0.606). The largest α moves across languages with the checkpoint; for Qwen3-8B it is
Thai, not Telugu or Bengali. PolyMath and Wikipedia also differ in sample lengths, domain, and
matrix size, so their exponent difference is not an isolated domain effect.

![Retained auxiliary measurement: α on n=250 PolyMath matrices vs. mean bits per shared question, for the two small models only. Error bars are the existing pilot subsample SDs.](figures/main/fig2_alpha_vs_competence.png)

Model-specific competence is measured by bits needed to encode each of 100 shared PolyMath
questions. The α–bits Spearman correlation is 0.750 (p=0.052, 7 languages) for OLMo-2 1B and
0.321 (p=0.482) for Qwen3-0.6B. Swahili needs the most bits in both models but does not have
the largest α. This is a counterexample to a simple monotone competence-to-rank reading.
These measurements have not been extended to the large models.

![Retained geometry comparison: final-token hidden-state effective rank and centered logit effective rank on the same n=300 character-protocol histories.](figures/main/fig3_hidden_vs_logit.png)

The hidden/logit rank correlation remains 0.829 (p=0.042, 6 languages) for OLMo-2 1B and 0.257
(p=0.623) for Qwen3-0.6B. These are pilot measurements with unadjusted p-values; they do not
establish a general hidden/output geometry law. Mean cosine gives a different Qwen ordering
(en 0.53 vs. te 0.37), illustrating the dependence on the chosen geometry statistic. We do
not pair these n=300 hidden states with n=2000 logit ranks.

# Interpretation and limitations

The most stable descriptive finding is that English has lower raw α and higher centered effective
rank than the other tested languages under the n=2000 token protocol. This survives the move to
7–8B models. The completed grid weakens the claim that α scales monotonically with language
resource level, and the untrained baseline prevents assigning the te/km contrast entirely to
scarce training data.

Several limits remain:

- Most n=2000 cells have one sampled set and one seed. We have **not** computed new 20-replicate
  subsampling estimates for these 58 large matrices. They are point estimates, not significance
  claims. The 1,440 stored subsampling rows cover only the original 72 pilot matrices; their SDs
  are 0.003–0.018 and are attached only to the matching run tags.
- Independent seed replication is limited to OLMo-2 1B token-window n=300 runs. Submatrices overlap
  their parent matrix and do not replace independent data replicates or supply training uncertainty.
- Wikipedia content is not parallel, character and token budgets control different things, and
  token-boundary cuts can include partial characters. The token-matched protocol mitigates one
  alignment issue but does not match all distributions.
- Parameter-count comparisons also change trained checkpoints. The Qwen untrained baseline,
  large-model competence/geometry measurements, and an untrained PolyMath baseline remain absent.
- Khmer is absent from PolyMath. Common Crawl share is a proxy, not a model-specific resource
  variable. The α fit covers a finite spectrum, and restricted top-50 KL does not measure the
  entire next-token distribution.

Next steps are independent n=2000 seeds, explicitly budgeted large-matrix subsampling, more
checkpoint baselines, and tokenization interventions with matched content. A stronger causal
claim needs those controls rather than another correlation of α with a resource proxy.

# Supplementary: design checks and pilot reference

## S1. Precision

![Precision comparison with top-k columns fixed to the fp32 selection. This is a small calibration matrix, not a full scale-up uncertainty estimate.](figures/supp/S1_precision.png)

The original precision comparison accidentally changed the top-k column identities. Repeating
it with fixed columns gave relative Frobenius errors of 0.030% for TF32 and 0.424% for bf16.
The fitted α was unchanged to three decimals in that check. Recorded fp32/bf16 times were
97.9/37.5 seconds (about 2.6×), with shared-GPU load; these are a local calibration, not a
universal throughput guarantee. The original 72 runs used fp32; the 96 added runs used bf16,
while stored arrays remain float32. Top-k sets are selected independently in ordinary runs,
so the controlled precision comparison does not prove equivalence of every run's column set.
The fp32 KV-cache shortcut check had maximum absolute logit difference 1.5×10⁻⁴.

## S2. Size and construction cost

![Left: stored n=300 pilot submatrix fits (dotted) and leading submatrices of n=2000 bf16 matrices (solid). Right: recorded construction times, not a common-hardware benchmark.](figures/supp/S2_size_and_cost.png)

Construction evaluates n² history–future pairs. The sum of recorded per-run construction times
is 175.2 hours; concurrent workers, GPU sharing, and precision differ, so this sum is neither
wall-clock project duration nor dedicated GPU-hours. Leading submatrices are not independent
replicates. The trained n=2000 α minus its quarter-entry submatrix α ranges from −0.022 to
+0.020 across protocols; the untrained range is +0.019 to +0.045. These checks support reduced
finite-size sensitivity for the trained scale-up runs, not a proof of convergence.

## S3. k and length alignment

![Stored fp32 pilot sensitivity to k, n=300.](figures/supp/S4_k_sensitivity.png)

The pilot k sweep is retained: variation across k=5–50 is below 0.019 for en/zh/ja/sw, about
0.027 for Telugu, and 0.045 for Khmer. It has not been rerun at n=2000.

![Lengths of n=300 character-protocol samples under the OLMo tokenizer.](figures/supp/S5_length_control.png)

Equal character budgets give markedly unequal token lengths. This motivates the token-window
and character-aligned token-matched controls, rather than treating character length as a
complete control for model-visible sequence length.

## S4. All pilot protocol point estimates, n=300


| model | protocol | en | zh | ja | sw | km | te |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo-2 1B | char (paper) | 0.462 | 0.575 | 0.543 | 0.549 | 0.642 | 0.680 |
| OLMo-2 1B | token window | 0.459 | 0.585 | 0.574 | 0.564 | 0.595 | 0.580 |
| OLMo-2 1B | char, token-matched | 0.462 | 0.580 | 0.576 | 0.580 | 0.668 | 0.654 |
| Qwen3-0.6B | char (paper) | 0.508 | 0.578 | 0.528 | 0.510 | 0.575 | 0.583 |
| Qwen3-0.6B | token window | 0.477 | 0.573 | 0.534 | 0.536 | 0.532 | 0.512 |
| Qwen3-0.6B | char, token-matched | 0.508 | 0.581 | 0.534 | 0.535 | 0.591 | 0.564 |
| OLMo-2 1B, step 0 | char (paper) · untrained | 0.218 | 0.240 | 0.236 | 0.228 | 0.501 | 0.528 |
| OLMo-2 1B, step 0 | token window · untrained | 0.244 | 0.178 | 0.210 | 0.212 | 0.431 | 0.501 |
| OLMo-2 7B | char (paper) | 0.443 | 0.534 | 0.508 | 0.504 | 0.597 | 0.601 |
| OLMo-2 7B | token window | 0.420 | 0.564 | 0.507 | 0.506 | 0.532 | 0.517 |
| Qwen3-8B | char (paper) | 0.435 | 0.534 | 0.488 | 0.493 | 0.505 | 0.515 |
| Qwen3-8B | token window | 0.465 | 0.534 | 0.542 | 0.512 | 0.592 | 0.573 |


The small models/step-0 rows above are fp32; the large-model rows are bf16. Seed-1/2 results
for the OLMo token-window pilot remain in the full tables; the presentation above uses seed 0.

# Reproducibility and output audit

All 168 configured matrices have paired metadata, complete raw/centered spectra, low-rank
errors, and the three downsizing fits in `results/summary_cache/`. The aggregate output has
168 summary rows, 104 correlation rows, and 63 diagnostic figures. The report table has
168 actual runs plus four explicitly marked reference reuses; sizes, precisions, full checkpoint
IDs, and tags are retained so different configurations cannot be averaged accidentally.

```bash
# Build inputs and matrices, if they are not already present:
uv run python scripts/prepare.py
uv run python scripts/run_matrices.py
uv run python scripts/run_scale.py --list
# Start run_scale.py workers on available GPUs for any unfinished scale-up runs.

# Existing summaries + stored pilot uncertainty -> tables and figures:
scripts/make_report.sh

# Optional, expensive: recompute 20 random submatrices for EVERY saved matrix:
scripts/make_report.sh --refresh-subsamples
```

The default report build reuses spectral summaries and existing subsampling results. It does
not launch a fresh large-matrix subsampling sweep. If the raw matrices are rebuilt, the analysis
script refreshes their stale summaries. Missing uncertainty estimates are kept missing.
Scientific interpretation in this Markdown report must still be reviewed when new evidence is added.

The raw `.npy` matrices total 48.23 GB (44.91 GiB); n=2000 accounts for 46.40 GB.
A largest matrix is 0.80 GB on disk, or 1.60 GB as float64 before SVD workspace.
Data, raw matrices, and summary caches are currently gitignored; preserve the caches separately
when transferring results. The report's figures can be redrawn from the report table and stored
measurements without repeating SVD. See `README.md` for setup and paths.

# Reference

Golowich, N., Liu, A., and Shetty, A. (2025).
[Sequences of Logits Reveal the Low Rank Structure of Language Models](https://arxiv.org/abs/2510.24966).

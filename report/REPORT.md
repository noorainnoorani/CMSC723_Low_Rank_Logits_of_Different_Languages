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

# Matrix and definitions

## Histories, futures, and selected tokens

A **history** h is a preceding context and a **future** f is a continuation supplied to the
model. We sample a set H of histories and a separate set F of futures in one language, then
evaluate every history–future combination. The word *future* denotes an input continuation;
the measured prediction is the next token **after** that continuation.

For each future f_j, we select k=50 candidate next tokens using the model's distribution after
f_j alone. Write the selected tokens, in descending probability order, as z_(j,1), …, z_(j,k).
This selection is fixed across histories, so each column measures how one candidate's score
changes with preceding context. Candidate sets can differ across futures and models.

Let V be the tokenizer vocabulary, b the model's document prefix, and a_M(z | x) the
next-token logit for token z after token sequence x. Define the vocabulary-centered score

$$
\ell_M(z\mid x)
=a_M(z\mid x)-\frac{1}{|V|}\sum_{v\in V}a_M(v\mid x).
$$

The **truncated extended logit matrix** is

$$
L_{i,(j,t)}=\ell_M\!\left(z_{j,t}\mid b\oplus h_i\oplus f_j\right),
\qquad
L\in\mathbb{R}^{|H|\times(k|F|)},
$$

where ⊕ joins token sequences. Rows index histories; columns index (future, selected-token)
pairs, grouped by future. Each entry is the selected token's score at the final input position.
Throughout this report, n means |H|=|F|. For example, n=2000
and k=50 give a 2000 × 100,000 matrix. Prefix handling, tokenization, column ordering, and
batching are specified in [Appendix A2](APPENDIX.md#a2-matrix-construction).

## Raw and centered matrices

The **raw** matrix L already subtracts the vocabulary mean in the definition above. The
**centered** matrix additionally removes each column's mean across histories:

$$
L^{\mathrm{c}}_{i,(j,t)}
=L_{i,(j,t)}-\frac{1}{|H|}\sum_{i'=1}^{|H|}L_{i',(j,t)}.
$$

This second operation removes the part of each candidate score shared across histories.
Raw spectra describe the full score matrix; centered spectra describe variation with history.

# Experimental methods

## Completed grid

| component | coverage |
|---|---|
| Trained checkpoints | `allenai/OLMo-2-0425-1B`, `allenai/OLMo-2-1124-7B`, `Qwen/Qwen3-0.6B-Base`, `Qwen/Qwen3-8B-Base` |
| Untrained checkpoint | OLMo-2 1B at `stage1-step0-tokens0B` |
| Wikipedia | 20231101 snapshot; en, zh, ja, sw, km, te |
| PolyMath | en, zh, ja, th, bn, sw, te; shared problem IDs and relative split positions |
| k | 50 selected next tokens per future |
| Seed replication | three seeds for OLMo-2 1B token-window runs at n=300; a separate fixed-48-token check uses 300 seeds per language (supplement below); otherwise seed 0 |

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

## Sampling and length controls

Wikipedia histories and futures come from separate articles in a seeded article stream. They
are combined across articles, so h and f are not assumed to form a natural passage. This
measures the response to a common construction rule in each language. The following controls
address differences in model-visible length and content:

| protocol | sampling rule | comparison it supports |
|---|---|---|
| char (paper) | Split a random 200-character window at a position sampled from 50–200, with nearby word-boundary adjustment where applicable | Equal nominal character budgets across languages |
| token window | Split a 48-token window at a position sampled from 12–48 using each model's tokenizer | Equal nominal token budgets across languages |
| char, token-matched | Rescale the character range using each language's tokens-per-character ratio relative to English | Comparable mean token lengths while retaining character-aligned splits |
| PolyMath (parallel) | Use the same problem IDs, history/future assignment, and relative split fractions across languages | Better control of semantic content |

Empty Wikipedia futures are discarded. PolyMath uses disjoint sets of 250 questions for
histories and 250 for futures; a history and a future in one matrix entry therefore come from
different questions. Token matching targets an average length, and token-window cuts can fall
inside a character. Exact sampling rules and rounding are in
[Appendix A1](APPENDIX.md#a1-sampling-and-length-controls).

English's token-matched reference is the existing English character matrix. We reuse it for
presentation, giving 172 report-table rows from 168 actual matrices; those four reused rows are
marked explicitly and are not independent observations.

## Comparison design and evaluation

Language comparisons hold the checkpoint, protocol, matrix size, k, and seed fixed. We use
the token-window protocol for the main n=2000 model-size comparison, and compare trained and
step-0 OLMo-2 1B under both character and token protocols. Parameter count changes together
with the trained checkpoint; the n=300 versus n=2000 comparison also changes precision and
sampled inputs. These comparisons describe the tested configurations without isolating a
single causal factor.

We summarize each raw and centered matrix with singular-value decay exponent α and
entropy-based effective rank. Larger α means faster fitted decay; effective rank describes
how broadly the singular values are distributed. Energy ranks give the number of components
needed to retain 90% or 99% of squared spectral mass. The numerical SVD procedure and exact
definitions are in [Appendix A3](APPENDIX.md#a3-svd-and-spectral-statistics).

For an operational approximation measure, we truncate the raw matrix's SVD to rank r and
measure the mean KL divergence from the original predictions. Both distributions are
renormalized over each future's 50 retained tokens. This is restricted KL in nats, rather than
full-vocabulary prediction loss; the approximation minimizes Frobenius error, not KL.
See [Appendix A4](APPENDIX.md#a4-low-rank-approximation-and-restricted-kl).

Resource comparisons use Spearman correlations across languages within each checkpoint,
protocol, and matrix size. Reported p-values are exploratory and unadjusted. Existing
20-replicate subsampling estimates cover only the original 72 pilot matrices; n=2000 results
remain point estimates. Independent seed replication covers the OLMo-2 1B token-window
pilot and a separate fixed-48-token check with 300 sampling seeds per language (supplement below). Subsampling, size checks, and correlation details are in
[Appendix A5](APPENDIX.md#a5-uncertainty-and-comparisons); auxiliary measurement procedures
are in [Appendix A6](APPENDIX.md#a6-auxiliary-measurements).

# Results

## 1. Length controls at n=2000

![OLMo-2 1B: mean combined history and future token counts under character windows, and raw α differences from English under character and token windows, n=2000, seed 0. Bars compare protocols within each language; they are point estimates.](figures/main/fig1_alpha_by_protocol.png)

The token-window range was chosen to approximate English's token lengths under the character
protocol. For OLMo-2 1B, mean history plus mean future lengths are 48.8 and 48.3 tokens,
respectively. The English α difference in the right panel is zero by definition for both
protocols; the English raw α values themselves differ (0.527 and 0.521).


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
- Independent seed replication covers OLMo-2 1B at n=300: the three-seed token-window pilot
  and the 300-seed fixed-48-token check below. It does not establish seed stability at n=2000
  or across models. Submatrices overlap their parent matrix and do not supply training uncertainty.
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


# Supplement: 300 sampling seeds with fixed 48-token spans

![Distribution of raw α across 300 sampling seeds per language, with boxplots and all seed estimates. OLMo-2 1B, Wikipedia, exactly 48 tokens for each history and future, n=300, k=50, bf16.](figures/supp/S6_fixed48_alpha_300seeds.png)

This additional check uses sampling seeds 0–299 in each of six languages (1,800 matrices).
The checkpoint is held fixed: these are data-sampling replicates, not model-training seeds.
Each matrix has 300 histories and 300 futures, with exactly 48 tokens per span and k=50
selected next-token columns per future (matrix shape 300 × 15,000). Each article contributes
to one set only. Raw α uses the same spectral fit as the main report, excluding the largest
and smallest singular values. This fixed-length protocol differs from the earlier 12–48-token
window protocol, so their estimates should not be pooled.

| Language | Mean α | Sample SD | Median α | Minimum α | Maximum α |
| --- | ---: | ---: | ---: | ---: | ---: |
| English (en) | 0.4668 | 0.0090 | 0.4658 | 0.4473 | 0.5135 |
| Swahili (sw) | 0.5007 | 0.0111 | 0.5000 | 0.4696 | 0.5640 |
| Japanese (ja) | 0.5795 | 0.0098 | 0.5791 | 0.5530 | 0.6199 |
| Chinese (zh) | 0.5904 | 0.0077 | 0.5908 | 0.5691 | 0.6120 |
| Khmer (km) | 0.6768 | 0.0118 | 0.6763 | 0.6413 | 0.7077 |
| Telugu (te) | 0.7239 | 0.0118 | 0.7246 | 0.6298 | 0.7515 |

The language medians follow en < sw < ja < zh < km < te. Sample SDs across seeds are
0.0077–0.0118; these describe sampling spread, not confidence intervals. Individual seed
estimates can depart substantially: Telugu seed 123 has α=0.6298 (median 0.7246), Swahili
seed 14 has α=0.5640 (median 0.5000), and English seed 122 has α=0.5135 (median 0.4658).
All values are retained. Their spectra and input samples have not been inspected here, so
this distribution alone does not establish whether the extremes reflect unusual sampled
content, spectral structure, numerical effects, or fit sensitivity.

Sources: [per-seed estimates](../results/seed_variability/fixed48_alpha_300seeds.csv),
[original figure PDF](../results/seed_variability/fixed48_alpha_300seeds.pdf),
[sampling script](../scripts/seed_variability.py), and
[plotting script](../scripts/plot_basic_seed_variability.py).
The 1,800 additional matrices are separate from the 168 configured runs audited above.

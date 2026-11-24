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
   language is 0.074 for OLMo-2 1B, 0.060 for OLMo-2 7B, 0.014 for Qwen3-0.6B, and 0.029 for
   Qwen3-8B. These are point-estimate differences, without new subsampling SDs at n=2000; at
   n=300 English is the lowest of the six main languages in every sampling seed tested
   (supplements below).
2. **The large te/km exponent is not evidence that training scarcity alone caused it.** Both
   languages already have large α in the untrained OLMo checkpoint, at n=2000 and under both
   character and token controls. With seventeen added languages (§3b), every language whose OLMo-2
   tokens are roughly 90% or more byte fragments has step-0 α 0.37–0.42 and every other language
   0.14–0.29; after training the split disappears. ja, zh, and ko, though partly fragmented, stay low
   alongside relatively diverse token distributions; the effective number of token types tracks step-0 α better
   than the byte-fragment share (§3c). This is consistent with tokenizer/input structure driving the step-0 effect; it does not
   identify a tokenizer-only causal effect.
3. **There is no general monotone resource-to-rank law in this grid.** Raw α, centered α, effective
   rank, and restricted KL give different orderings. Resource correlations are computed for OLMo
   only, because Qwen3's training-data language mix is not public; none is consistent across
   protocols. Larger models generally have slower decay and higher centered effective rank,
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
| Seed replication | three seeds for OLMo-2 1B token-window runs at n=300; separate checks use 100 (OLMo-2 1B) and 10 (OLMo-2 7B) token-window seeds and 300 fixed-48-token seeds per language (supplements below); otherwise seed 0 |

| histories = futures | matrix shape | number of matrices | forward-pass precision |
|---|---|---|---|
| 250, PolyMath | 250 × 12,500 | 28 | bf16 |
| 300, Wikipedia | 300 × 15,000 | 82 | bf16 |
| 2000, Wikipedia | 2000 × 100,000 | 58 | bf16 |
| **Total** | | **168** | **bf16** |

The 7–8B models have character and token protocols at n=300, and token-window runs at n=2000.
The small models additionally have character and token-matched runs at n=2000. The untrained
baseline covers the character and token-window protocols at both sizes. Every forward pass uses
bf16; the 72 small-model pilot runs, first built in fp32, were rebuilt in bf16 so that no
comparison mixes precisions (S1). Stored matrices are float32 arrays; SVD and spectral fitting
use float64.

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
with the trained checkpoint; the n=300 versus n=2000 comparison also changes the sampled
inputs. These comparisons describe the tested configurations without isolating a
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
protocol, and matrix size, for OLMo only (Qwen3's training-data language mix is not public).
Reported p-values are exploratory and unadjusted. Existing 20-replicate subsampling estimates
cover only the 72 small-model pilot matrices; n=2000 results remain point estimates.
Independent seed replication covers the OLMo-2 1B token-window pilot, 100 (OLMo-2 1B) and 10
(OLMo-2 7B) token-window seeds per language, and a fixed-48-token check with 300 seeds per
language (supplements below). Subsampling, size checks, and correlation details are in
[Appendix A5](APPENDIX.md#a5-uncertainty-and-comparisons); auxiliary measurement procedures
are in [Appendix A6](APPENDIX.md#a6-auxiliary-measurements).

# Results

## 1. Length controls at n=2000

![OLMo-2 1B: mean combined history and future token counts under character windows, and raw α differences from English under character and token windows, n=2000, seed 0. Bars compare protocols within each language; they are point estimates.](figures/main/fig1_alpha_by_protocol.png)

The token-window range was chosen to approximate English's token lengths under the character
protocol. For OLMo-2 1B, mean history plus mean future lengths are 48.8 and 48.3 tokens,
respectively. The English α difference in the right panel is zero by definition for both
protocols; the English raw α values themselves differ (0.472 and 0.462).


| model | protocol | en | zh | ja | sw | km | te |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo-2 1B | char (paper) | 0.472 | 0.548 | 0.519 | 0.537 | 0.586 | 0.616 |
| OLMo-2 1B | token window | 0.462 | 0.553 | 0.538 | 0.544 | 0.550 | 0.537 |
| OLMo-2 1B | char, token-matched | 0.472 | 0.552 | 0.550 | 0.555 | 0.602 | 0.595 |
| Qwen3-0.6B | char (paper) | 0.499 | 0.541 | 0.512 | 0.520 | 0.543 | 0.556 |
| Qwen3-0.6B | token window | 0.493 | 0.552 | 0.518 | 0.529 | 0.514 | 0.507 |
| Qwen3-0.6B | char, token-matched | 0.499 | 0.548 | 0.521 | 0.533 | 0.557 | 0.552 |


Under the character protocol, OLMo's α ranges from 0.472 (en) to 0.616 (te). Equalizing token
budgets reduces this range to 0.090, with the five non-English values within 0.016 of one another.
For Qwen3-0.6B the range is about 0.06 under every protocol. Character alignment still matters: the token-matched
control does not eliminate the te/km differences, and its ranking is not interchangeable with
the token-window ranking. Thus length controls reduce a confound rather than establishing a
resource-level explanation.

## 2. Matrix size and model size

![Left: token-window results at n=300 and n=2000 for the small models. Right: all four trained models at n=2000. Point estimates throughout.](figures/main/fig4_scale_and_model_size.png)


| model | protocol | en | zh | ja | sw | km | te |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo-2 1B | token window | 0.462 | 0.553 | 0.538 | 0.544 | 0.550 | 0.537 |
| OLMo-2 7B | token window | 0.438 | 0.544 | 0.499 | 0.504 | 0.520 | 0.500 |
| Qwen3-0.6B | token window | 0.493 | 0.552 | 0.518 | 0.529 | 0.514 | 0.507 |
| Qwen3-8B | token window | 0.460 | 0.511 | 0.489 | 0.498 | 0.555 | 0.531 |


For OLMo-2 1B, the token-window language range falls from 0.140 at n=300 to 0.090 at n=2000;
for Qwen3-0.6B it falls from 0.101 to 0.059. English's α increases from 0.381 to 0.462 for OLMo
and from 0.394 to 0.493 for Qwen. The pilot overstated part of the cross-language contrast.
This is not a pure n ablation: pilot and scale-up runs also differ in column selection and
sampled sets, although both now use bf16 forward passes.

At n=2000, OLMo-2 7B has lower raw α than OLMo-2 1B in all six languages. Qwen3-8B has lower α
than Qwen3-0.6B in four languages; Khmer (0.555 vs. 0.514) and Telugu (0.531 vs. 0.507) are the
exceptions. Centered effective rank increases in every language in both model-family comparisons.
The n=300 Qwen token-window results do not show a uniform decrease with model size (lower in
two of six languages), so the model-size observation depends
on scale and metric. Differences in training and checkpoint design prevent a parameter-count-only
causal interpretation.

### 2a. Nested Wikipedia size scaling: English, Chinese, and French

![Raw α versus n for English, Chinese, and French Wikipedia, with all 29 sizes completed in each language.](figures/main/fig_wikipedia_scaling_by_language.png)

This follow-up constructs one 10,000-history × (10,000-future × 50-candidate)
OLMo-2 1B matrix per language from `wikimedia/wikipedia`, `20231101.en`,
`20231101.zh`, and `20231101.fr`, using the same
12–48-token windows and separator prefix as the multilingual experiments.
It is separate from the OLMo-mix wiki paper reproduction. The 29 requested sizes
run from n=10 to n=10,000, approximately eight per decade; every point uses an
exact leading submatrix of the same draw, with fixed top-k columns and bf16
inference. Spectra and corrected α fits are computed separately for each size.
The figure compares raw α, the statistic used in the paper reproduction.
At n=300, α is 0.381 / 0.510 / 0.405 for en / zh / fr; at n=10,000 it is
0.508 / 0.572 / 0.514. English and French are close at the largest size,
while Chinese remains higher. There is one sampling seed per language;
increasing n does not control the diversity of the sampled histories.
Neither this finite size range nor very small-n fits establish
asymptotic behavior. See the [run notes](../results/wikipedia_scaling/README.md).

### 2b. Comparison with the paper-reproduction draw

![Raw α versus history count for the two English draws; completed sizes only.](figures/main/fig_english_scaling_comparison_raw.png)

The comparison reanalyzes the saved OLMo-mix wiki OLMo-2 1B reproduction
matrix on HPC CPUs, using the same 29 requested history counts and corrected
fitting routines as the Wikipedia curve. Each point retains the first n
histories and min(n, 9,929) futures, so the last reproduction point has fewer
futures than histories. The plot updates from completed results only.
Corpora, window sampling, and prefixes differ, and each curve uses one draw;
their difference does not isolate a corpus effect. See the
[reproduction scaling run notes](../results/reproduction_scaling/README.md).

### 2c. Language differences exceed sampling-seed variation at n=300

We reran the seed-level analysis using the corrected `alpha` column, with 23 languages,
12–48-token windows, k=50 and bf16. Here n=300 is the number of histories and futures per
matrix; the independent observations assumed by the tests are the fitted α values across
sampling seeds, not the matrix entries or singular values.

| Model | Seeds per language | Kruskal–Wallis H | p | Welch + Holm significant pairs | Mann–Whitney + Holm significant pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| OLMo-2 1B | 100 | 1932 | < 1e-300 | 228 / 253 | 226 / 253 |
| OLMo-2 7B | 10 | 220 | 1.5e-34 | 212 / 253 | 201 / 253 |

Pairwise tests are two-sided, with Holm correction over all 253 pairs within each model
(family-wise level 0.05). Welch tests differences in means; the rank-based sensitivity test
addresses distributional differences. The broad conclusion survives both tests, but individual
pair decisions can differ. For the six main languages, 13/15 pairs differ for 1B under the
23-language correction: sw–km and km–zh do not. For 7B, 12/15 differ; ja–te, te–sw, and sw–km
do not. Failure to reject is not evidence of equivalence.

For 1B, the median within-language seed SD is 0.011, compared with 0.048 for the SD of language
means. Thus the evidence supports cross-language differences conditional on these models,
corpora, matrix size and sampling protocol. Identical seed labels do not identify parallel
texts across languages. Article reuse and shared random-number streams limit the independence
assumption; these tests do not quantify uncertainty over new corpora, model initializations,
or larger matrices. Pairwise 95% intervals are pointwise, not multiplicity-adjusted.

Full results and reproducible commands: [statistical analysis](../results/tables/language_stats.md),
`scripts/report/language_stats.py`. Test definitions follow the SciPy documentation for
[Kruskal–Wallis](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kruskal.html)
and [Welch's test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html).

## 3. What is present before training?

### 3a. Six main languages at n=2000

![OLMo-2 1B trained and step-0 checkpoints under both controls, n=2000.](figures/main/fig5_training_baseline.png)


| model | protocol | en | zh | ja | sw | km | te |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo-2 1B, step 0 | char (paper) · untrained | 0.286 | 0.298 | 0.308 | 0.290 | 0.511 | 0.536 |
| OLMo-2 1B, step 0 | token window · untrained | 0.308 | 0.252 | 0.270 | 0.289 | 0.457 | 0.504 |


At step 0, te/km remain separated from en/zh/ja/sw. Under the token window the trained-minus-step-0
α differences are:


| en | zh | ja | sw | km | te |
| --- | --- | --- | --- | --- | --- |
| 0.155 | 0.301 | 0.268 | 0.255 | 0.093 | 0.033 |


Training changes te/km much less than zh/ja/sw. These differences are descriptive changes in fitted
exponents, not an additive decomposition of a causal training effect. The stored pilot input
statistics provide a plausible mechanism: OLMo uses 5,136 distinct token types for English versus
1,106 for Khmer and 492 for Telugu, and 244 distinct future-final tokens versus 68 and 57.
Repeated token patterns can constrain the logit spectrum before learning. The untrained checkpoint
also includes the architecture, initialization, tokenizer, and sampling protocol, so it does not
isolate which of these mechanisms is responsible.

### 3b. Step-0 α is high for scripts split into bytes (23 languages, n=300)

To test whether the km/te step-0 result reflects tokenization, ten languages outside the main grid were
added: four in Latin script (so, zu, ha, yo) and six in scripts that the OLMo-2 byte-level BPE barely
covers (ka, hy, lo, my, si, am). Four further script controls are Korean (ko, Hangul), Arabic (ar),
Greek (el), and Russian (ru, Cyrillic), and three high-resource Latin-script controls are French (fr),
German (de), and Spanish (es). Matrices use OLMo-2 1B trained and step 0, 12–48-token windows, n=300,
bf16, with the same Wikipedia sampler. The ko/ar/el/ru step-0 seeds 1–4 and fr/de/es step-0 seeds 0–4 are read from
results/matrices/token_window_seeds/; the other added-language matrices and seed-0 controls are
under results/tokenization/. These runs are separate from the main experiment grid.

![Byte-fragment share (top) and raw α for trained and step-0 OLMo-2 1B (bottom), 23 languages.](figures/main/fig5_tokenization.png)

| Language | Script | Byte fragments | Types | Effective types | α step 0 | α trained |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **sw** | Latin | 0% | 3,002 | 654 | 0.19 | 0.51 |
| de | Latin | 0% | 4,436 | 1,401 | 0.17 | 0.41 |
| zu | Latin | 0% | 3,103 | 763 | 0.15 | 0.50 |
| es | Latin | 0% | 4,557 | 1,152 | 0.21 | 0.42 |
| **en** | Latin | 0% | 5,136 | 1,309 | 0.22 | 0.38 |
| fr | Latin | 0% | 4,168 | 1,027 | 0.18 | 0.40 |
| so | Latin | 1% | 3,159 | 684 | 0.16 | 0.55 |
| ru | Cyrillic | 2% | 1,373 | 357 | 0.17 | 0.41 |
| ha | Latin | 2% | 2,875 | 577 | 0.18 | 0.48 |
| ar | Arabic | 3% | 652 | 86 | 0.25 | 0.48 |
| yo | Latin (diacritics) | 11% | 3,353 | 400 | 0.25 | 0.57 |
| el | Greek | 17% | 647 | 57 | 0.29 | 0.49 |
| **ja** | Kana + Kanji | 38% | 2,136 | 496 | 0.17 | 0.49 |
| ko | Hangul | 51% | 1,827 | 345 | 0.17 | 0.48 |
| **zh** | Hanzi | 52% | 2,750 | 578 | 0.14 | 0.52 |
| ka | Georgian | 90% | 1,018 | 14 | 0.41 | 0.52 |
| hy | Armenian | 91% | 810 | 17 | 0.41 | 0.48 |
| **km** | Khmer | 92% | 1,106 | 26 | 0.37 | 0.52 |
| lo | Lao | 94% | 1,225 | 24 | 0.42 | 0.50 |
| my | Myanmar | 96% | 512 | 14 | 0.42 | 0.48 |
| **te** | Telugu | 97% | 492 | 20 | 0.42 | 0.50 |
| si | Sinhala | 97% | 778 | 23 | 0.40 | 0.51 |
| am | Ge'ez | 98% | 719 | 21 | 0.41 | 0.49 |

**Bold** = the six main languages. Tokenizer statistics come from seed-0 n=300 character-window samples
(600 texts per language). A byte fragment is a token that decodes to U+FFFD on its own. The percentage is the share of token occurrences, not the percentage of characters split. Effective types
is $2^H$, where $H$ is the entropy (bits) of the token-frequency distribution. α is the median over
sampling seeds 0–4 for every language and checkpoint.

- **Step 0:** the eight most fragmented languages (rounded byte-fragment shares 90–98%) have
  median α 0.37–0.42; the other fifteen have 0.14–0.29. Across all 115 step-0 matrices, the lowest
  value in the first group (0.365, km) is above the highest in the second (0.289, el).
- **Added script controls:** ko has 51% byte fragments but α 0.173, close to ja/zh; ru is also low
  (0.166). ar (0.254) and el (0.289) occupy intermediate positions and have fewer effective token
  types (86 and 57) than ko/ru (345 and 357). fr, de, and es are low as well (0.183, 0.168, 0.205). These are language comparisons using one untrained
  checkpoint; seeds 0–4 resample the texts, not the model initialization.
- **Trained:** the groups no longer separate. en, fr, de, es, and ru are 0.38–0.42, and the others lie
  in 0.48–0.57.
  yo (0.566) and so (0.551) remain above every seed of the other languages, but this ordering does
  not follow fragmentation.

### 3c. Why ja, zh, and ko stay low at step 0

ja, zh, and ko have 38%, 52%, and 51% byte fragments, respectively, but step-0 α of
0.166, 0.145, and 0.173. Example sentences under the OLMo-2 tokenizer (orange = a character split into byte-fragment tokens; subscript = number of tokens):

<div class="ex"><b>zh</b> <span class="tk">北京</span><span class="tk">是</span><span class="tk">中国</span><span class="tk">的</span><span class="tk">首</span><span class="tk">都</span><span class="tk">。</span> <span class="gl">9 chars → 7 tokens · Beijing is the capital of China.</span></div>
<div class="ex"><b>zh</b> <span class="tk">我</span><span class="tk fr">喜<sub>2</sub></span><span class="tk fr">欢<sub>2</sub></span><span class="tk fr">猫<sub>3</sub></span><span class="tk">。</span> <span class="gl">5 chars → 9 tokens · I like cats.</span></div>
<div class="ex"><b>ko</b> <span class="tk">서</span><span class="tk fr">울<sub>2</sub></span><span class="tk">은</span><span class="tk">␣대</span><span class="tk">한</span><span class="tk fr">민<sub>2</sub></span><span class="tk fr">국<sub>2</sub></span><span class="tk">의</span><span class="tk">␣수</span><span class="tk">도</span><span class="tk">다</span><span class="tk">.</span> <span class="gl">14 chars → 15 tokens · Seoul is the capital of South Korea.</span></div>
<div class="ex"><b>ko</b> <span class="tk">나</span><span class="tk">는</span><span class="tk fr">␣고<sub>2</sub></span><span class="tk fr">양<sub>2</sub></span><span class="tk">이</span><span class="tk">를</span><span class="tk fr">␣좋<sub>2</sub></span><span class="tk">아</span><span class="tk">한다</span><span class="tk">.</span> <span class="gl">13 chars → 13 tokens · I like cats.</span></div>
<div class="ex"><b>km</b> <span class="tk fr">ភ<sub>2</sub></span><span class="tk fr">្ន<sub>2</sub></span><span class="tk fr">ំ<sub>2</sub></span><span class="tk fr">ព<sub>2</sub></span><span class="tk fr">េ<sub>2</sub></span><span class="tk fr">ញ<sub>2</sub></span><span class="tk fr">ជ<sub>2</sub></span><span class="tk fr">ារ<sub>2</sub></span><span class="tk fr">ាជ<sub>2</sub></span><span class="tk fr">ធ<sub>2</sub></span><span class="tk fr">ាន<sub>2</sub></span><span class="tk fr">ី<sub>2</sub></span><span class="tk fr">ន<sub>2</sub></span><span class="tk fr">ៃ<sub>2</sub></span><span class="tk fr">ក<sub>2</sub></span><span class="tk fr">ម<sub>2</sub></span><span class="tk fr">្ព<sub>2</sub></span><span class="tk fr">ុ<sub>2</sub></span><span class="tk fr">ជ<sub>2</sub></span><span class="tk">ា</span><span class="tk fr">។<sub>2</sub></span> <span class="gl">26 chars → 41 tokens · Phnom Penh is the capital of Cambodia.</span></div>
<div class="ex"><b>te</b> <span class="tk fr">హ<sub>2</sub></span><span class="tk fr">ై<sub>2</sub></span><span class="tk fr">ద<sub>2</sub></span><span class="tk fr">ర<sub>2</sub></span><span class="tk fr">ా<sub>2</sub></span><span class="tk fr">బ<sub>2</sub></span><span class="tk fr">ా<sub>2</sub></span><span class="tk fr">ద<sub>2</sub></span><span class="tk fr">్<sub>2</sub></span><span class="tk fr">␣త<sub>2</sub></span><span class="tk fr">ె<sub>2</sub></span><span class="tk fr">ల<sub>2</sub></span><span class="tk fr">ం<sub>2</sub></span><span class="tk fr">గ<sub>2</sub></span><span class="tk fr">ా<sub>2</sub></span><span class="tk fr">ణ<sub>2</sub></span><span class="tk fr">␣ర<sub>2</sub></span><span class="tk fr">ా<sub>2</sub></span><span class="tk fr">జ<sub>2</sub></span><span class="tk fr">ధ<sub>2</sub></span><span class="tk fr">ా<sub>2</sub></span><span class="tk fr">న<sub>2</sub></span><span class="tk fr">ి<sub>2</sub></span><span class="tk">.</span> <span class="gl">26 chars → 47 tokens · Hyderabad is the capital of Telangana.</span></div>

- The Chinese examples include whole-character and multi-character word tokens (北京,
  中国), while other characters (猫, 喜欢) are split.
- Korean also mixes whole tokens (서, 은, 의, 한다) with syllables split into byte pieces (울, 민,
  국). Its samples contain 362 distinct fragment types and 345 effective token types, despite 51%
  of tokens being byte fragments. Its low step-0 α (0.173) therefore extends the ja/zh comparison
  to Hangul; fragmentation alone does not account for the difference from km/te.
- Split Han characters (used in Chinese and Japanese) still give varied pieces: the observed
  samples contain 392 distinct fragment types in zh and 362 in ja, versus 62–82 in km/te.
  Nearby code points can share UTF-8 prefixes, but actual token sharing also depends on BPE
  merges and context; script block size alone does not determine token concentration.
- The quantity that separates the groups is the frequency-weighted diversity of tokens: 14–26
  effective types for the eight byte-split scripts, 57–1,401 for the others, including ja (496),
  zh (578), and ko (345). Over 23 languages, step-0 α has Spearman ρ = −0.77 with effective types and 0.68 with
  byte-fragment share. This is an association, not a proof that token concentration causes the
  spectral difference; the step-0 checkpoint is a single initialization.

**Why splitting can concentrate the token distribution.** Splitting alone is not sufficient. Different
characters can share the same UTF-8 byte prefix, which becomes a repeated token when the tokenizer
does not merge the whole character. The OLMo-2 tokenizer encodes these isolated Telugu characters as follows:

| Character | UTF-8 bytes | Token IDs |
| --- | --- | --- |
| క | `e0 b0 95` | `[32405, 243]` |
| గ | `e0 b0 97` | `[32405, 245]` |
| త | `e0 b0 a4` | `[32405, 97]` |
| న | `e0 b0 a8` | `[32405, 101]` |

The common first two bytes, `e0 b0`, are token ID **32405**. Across these four isolated encodings,
four of the eight tokens are identical; the other token still distinguishes each character.
This illustrates how different characters can contribute the same fragment repeatedly. It is not
a claim that exactly half of all Telugu tokens are this fragment; BPE merges also depend on context.
The ja/zh/ko samples contain 362–392 distinct fragment types, compared with 62–82 for km/te, so
fragmentation need not imply the same degree of token concentration. These encodings are generated by
scripts/report/tokenization_examples.py and saved in results/tables/tokenization_shared_fragments.md.

**What this does not prove.** BPE is reversible: complete token sequences retain the character
differences. Under a toy mean-pooling encoder, a shared fragment gives

$$z_i=\tfrac12(e_{\mathrm{shared}}+e_i),\qquad
z_i-\bar z=\tfrac12(e_i-\bar e).$$

The common component disappears on centering, leaving a uniform rescaling. This can reduce the
magnitude of between-input variation without reducing its rank or changing its normalized singular
spectrum. Likewise, a logit matrix $L=\mathbf1 b^\top+\varepsilon Z$ satisfies
$PL=\varepsilon PZ$, where $P=I-\mathbf1\mathbf1^\top/n$: changing $\varepsilon>0$ alone does not
change the centered spectral shape or centered fitted α. Establishing the proposed mechanism requires showing
that repeated fragments reduce independent variation directions or change the actual model's spectral
shape, beyond adding a common component or shrinking all variation.

**Sensitivity check of the explanation.** Recomputing correlations from the committed
23-language table gives step-0 Spearman ρ=+0.680 with fragment share and −0.766 with effective
token types. Excluding ja/zh/ko gives +0.845 and −0.823 (20 languages), consistent with the
meeting's observation. However, within the eight heavily fragmented scripts these correlations
are only +0.262 and −0.310; within the other fifteen languages they are −0.046 and −0.257.
All four within-group unadjusted p-values exceed 0.35. Small groups and restricted predictor
ranges limit these checks, but the pooled association largely reflects separation between
script groups, rather than an established within-group dose-response relationship.
These are exploratory subsets, not independent confirmatory tests. See
[recomputed sensitivity table](../results/tables/tokenization_sensitivity.csv), generated by
`scripts/report/tokenization_sensitivity.py`.

There is also a protocol mismatch: tokenizer diversity was measured on seed-0 character-window
texts, whereas these α values come from token-window matrices. The next discriminating experiment
should measure fragment repetition and centered input/hidden-state spectra on the exact same
histories and futures as the logit matrices. A length-matched control that selectively varies
shared-fragment repetition, with a random-token control and multiple random initializations,
would test whether repetition changes spectral shape beyond a common offset. Such synthetic
inputs would test a mechanism, not preserve natural-language meaning. No such intervention was
run in this analysis. Current evidence supports token concentration as a plausible explanation,
not a demonstrated causal account of low-rank logits.

### 3d. Token diversity before training; resources after?

![Training-associated change in α against Common Crawl share for 23 languages.](figures/main/fig_training_delta_cc_n300.png)

For OLMo-2 1B token windows at n=300, the difference between the trained and step-0
five-seed medians has Spearman ρ = +0.07 (p=0.737; 23 languages) with Common Crawl
share. This exploratory comparison does not establish a monotonic association. The share is a
resource proxy, not a measure of the model's training exposure.

![Training-associated change in raw and history-centered α at n=2000.](figures/main/fig_training_delta_cc_n2000.png)

The n=2000 comparison pairs language and seed 0 across checkpoints within each protocol.
For token windows, ρ = +0.37 for both raw and history-centered Δα; for character windows,
ρ = +0.31 and +0.71, respectively (six languages; unadjusted p ≥ 0.11). These small-sample
results are exploratory. Δα is a checkpoint comparison, not an additive isolation of training
from tokenizer or input effects; the n=300 results use one untrained initialization.

![Step-0 α against effective token types.](figures/main/fig5_token_diversity.png)

Spearman correlations over the 23 languages (results/tables/tokenization_correlations.csv):

| | effective types | byte fragments | Common Crawl share | Wikipedia articles |
| --- | ---: | ---: | ---: | ---: |
| step-0 α | −0.77 (p<0.001) | +0.68 (p<0.001) | −0.29 (p=0.188) | −0.30 (p=0.159) |
| trained α | −0.30 (p=0.168) | +0.32 (p=0.140) | −0.62 (p=0.002) | −0.71 (p<0.001) |
| gain (trained − step 0) | +0.68 (p<0.001) | −0.65 (p=0.001) | +0.07 (p=0.737) | +0.11 (p=0.631) |

- Byte-split scripts gain only 0.07–0.15 from training; the others gain 0.17–0.39. Training gains
  differ by group, rather than applying a uniform shift.
- Trained α correlates negatively with Common Crawl share (ρ = −0.62, p=0.002) and Wikipedia size
  (ρ = −0.71, p<0.001) over 23 languages. The correlation is carried by the five large European
  languages: en, fr, de, es, and ru have trained α 0.38–0.42, and every other language 0.48–0.57.
  Without those five, the correlations are −0.25 (p=0.320) and −0.39 (p=0.106). ja and zh have
  Common Crawl shares similar to fr and es (4–5%) but trained α 0.49 and 0.52. The five languages
  also have the most bytes per token (3.3–4.1, versus at most 2.7 elsewhere), so data quantity and
  how well the tokenizer fits them cannot be separated here. The p-values are exploratory, without
  correction for multiple comparisons; resource proxies use the sources in configs/languages.yaml.
- yo has the highest trained α (0.566). Its step-0 α is 0.249, below ar and el;
  its tone-marked letters are split into bytes or single characters (400 effective types). It gains a
  typical +0.32. so (0.551) starts low (0.159) and gains the most (+0.39). The two languages thus
  reach high trained α from different step-0 levels.
- Text redundancy, measured by the gzip ratio of the samples, behaves like token diversity (step-0
  ρ = −0.81, as strong as effective types) and does not single out yo (0.47, like the other Latin-script languages).

Source: scripts/run_extra_langs.py (matrices), scripts/measure/tokenizer_stats.py (statistics),
scripts/report/tokenization.py (tables and figures), scripts/report/tokenization_examples.py.

## 4. Centering and operational approximation matter


| model | statistic | en | zh | ja | sw | km | te |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo-2 1B | raw α | 0.462 | 0.553 | 0.538 | 0.544 | 0.550 | 0.537 |
| OLMo-2 1B | centered α | 0.459 | 0.503 | 0.518 | 0.472 | 0.497 | 0.486 |
| OLMo-2 7B | raw α | 0.438 | 0.544 | 0.499 | 0.504 | 0.520 | 0.500 |
| OLMo-2 7B | centered α | 0.433 | 0.486 | 0.467 | 0.441 | 0.488 | 0.463 |
| Qwen3-0.6B | raw α | 0.493 | 0.552 | 0.518 | 0.529 | 0.514 | 0.507 |
| Qwen3-0.6B | centered α | 0.478 | 0.526 | 0.498 | 0.449 | 0.475 | 0.483 |
| Qwen3-8B | raw α | 0.460 | 0.511 | 0.489 | 0.498 | 0.555 | 0.531 |
| Qwen3-8B | centered α | 0.423 | 0.466 | 0.441 | 0.433 | 0.468 | 0.440 |


English has the largest centered effective rank in each model, but it does not have the smallest
centered α in Qwen3-0.6B: Swahili's 0.449 is below English's 0.478. Centering also reduces the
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
model, protocol, and n=2000 fixed. They cover OLMo-2 only: Qwen3's training-data language mix
is not public, so a Common Crawl proxy says even less about it. The share is the project's
configured corpus snapshot, not a measurement of OLMo's training mixture. Token-matched correlations use the five
actual non-English matrices, without inserting the reused English reference.


| model | protocol | languages | ρ | p (uncorrected) |
| --- | --- | --- | --- | --- |
| OLMo-2 1B | char (paper) | 6 | -0.714 | 0.111 |
| OLMo-2 1B | char, token-matched | 5 | -0.900 | 0.037 |
| OLMo-2 1B | token window | 6 | -0.543 | 0.266 |
| OLMo-2 7B | token window | 6 | -0.657 | 0.156 |


All four correlations are negative (higher Common Crawl share, lower α), driven largely by
English having the lowest α. Only the five-language token-matched row has a nominal p below
0.05 (p=0.037). This is not evidence for a general gradient: the full output contains 64
model/protocol/size/metric tests, these p-values are unadjusted, and languages are a small,
selected set. Centered α gives much weaker correlations (ρ=−0.03 for OLMo-2 1B and −0.49 for
OLMo-2 7B under the token window). The pilot's stronger claims about a graded resource effect are not supported
uniformly by the completed grid.

## 6. Parallel content and the retained pilot measurements

**PolyMath, n=250, raw α**


| model | protocol | en | zh | ja | th | bn | te | sw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo-2 1B | PolyMath (parallel) | 0.537 | 0.570 | 0.569 | 0.563 | 0.616 | 0.652 | 0.589 |
| OLMo-2 7B | PolyMath (parallel) | 0.536 | 0.562 | 0.555 | 0.553 | 0.580 | 0.597 | 0.552 |
| Qwen3-0.6B | PolyMath (parallel) | 0.520 | 0.538 | 0.553 | 0.515 | 0.604 | 0.560 | 0.519 |
| Qwen3-8B | PolyMath (parallel) | 0.431 | 0.519 | 0.465 | 0.534 | 0.501 | 0.458 | 0.466 |


English is lowest for both OLMo models and Qwen3-8B; for Qwen3-0.6B, Thai (0.515) and Swahili
(0.519) are slightly lower than English (0.520). The largest α moves across languages with the checkpoint; for Qwen3-8B it is
Thai, not Telugu or Bengali. PolyMath and Wikipedia also differ in sample lengths, domain, and
matrix size, so their exponent difference is not an isolated domain effect.

![Retained auxiliary measurement: α on n=250 PolyMath matrices vs. mean bits per shared question, for the two small models only. Error bars are the existing pilot subsample SDs.](figures/main/fig2_alpha_vs_competence.png)

Model-specific competence is measured by bits needed to encode each of 100 shared PolyMath
questions. The α–bits Spearman correlation is 0.750 (p=0.052, 7 languages) for OLMo-2 1B and
0.107 (p=0.819) for Qwen3-0.6B. Swahili needs the most bits in both models but does not have
the largest α. This is a counterexample to a simple monotone competence-to-rank reading.
These measurements have not been extended to the large models.

# Interpretation and limitations

The most stable descriptive finding is that English has lower raw α and higher centered effective
rank than the other tested languages under the n=2000 token protocol. This survives the move to
7–8B models. The completed grid weakens the claim that α scales monotonically with language
resource level, and the untrained baseline prevents assigning the te/km contrast entirely to
scarce training data.

Several limits remain:

- Most n=2000 cells have one sampled set and one seed. We have **not** computed new 20-replicate
  subsampling estimates for these 58 large matrices. They are point estimates, not significance
  claims. The 1,440 stored subsampling rows cover only the 72 small-model pilot matrices; their
  SDs are 0.003–0.015 and are attached only to the matching run tags.
- Independent seed replication is at n=300: the three-seed token-window pilot, 100 OLMo-2 1B and
  10 OLMo-2 7B token-window seeds, and the 300-seed fixed-48-token check below. It does not
  establish seed stability at n=2000 or for Qwen. Submatrices overlap their parent matrix and do not supply training uncertainty.
- Wikipedia content is not parallel, character and token budgets control different things, and
  token-boundary cuts can include partial characters. The token-matched protocol mitigates one
  alignment issue but does not match all distributions.
- Parameter-count comparisons also change trained checkpoints. The Qwen untrained baseline,
  large-model competence/geometry measurements, and an untrained PolyMath baseline remain absent.
- Khmer is absent from PolyMath. Common Crawl share is a proxy, not a model-specific resource
  variable, and resource correlations exclude Qwen3, whose training-data mix is not public. The α fit covers a finite spectrum, and restricted top-50 KL does not measure the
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
universal throughput guarantee. The 72 small-model pilot runs were first built in fp32; they
were rebuilt in bf16 so every run shares one precision. For the eight n=300 OLMo-2 1B
token-window runs present in both precisions (top-k selected independently in each), raw α
differs by at most 0.0015 and centered α by at most 0.0018, far below the seed spread
(SD 0.008–0.014). The fp32 runs are kept under `fp32_pilot/` for this comparison.
The fp32 KV-cache shortcut check had maximum absolute logit difference 1.5×10⁻⁴.

## S2. Size and construction cost

![Left: stored n=300 pilot submatrix fits (dotted) and leading submatrices of n=2000 matrices (solid). Right: recorded construction times, not a common-hardware benchmark.](figures/supp/S2_size_and_cost.png)

Construction evaluates n² history–future pairs. The sum of recorded per-run construction times
is 175.2 hours; concurrent workers, GPU sharing, and precision differ, so this sum is neither
wall-clock project duration nor dedicated GPU-hours. Leading submatrices are not independent
replicates. The trained n=2000 α minus its quarter-entry submatrix α ranges from −0.002 to
+0.026 across protocols; the untrained range is +0.025 to +0.041. These checks support reduced
finite-size sensitivity for the trained scale-up runs, not a proof of convergence.

## S3. k and length alignment

![Pilot sensitivity to k, n=300.](figures/supp/S4_k_sensitivity.png)

The pilot k sweep is retained: variation across k=5–50 is at most 0.019 for en/zh/ja/sw, about
0.029 for Telugu, and 0.048 for Khmer. It has not been rerun at n=2000.

![Lengths of n=300 character-protocol samples under the OLMo tokenizer.](figures/supp/S5_length_control.png)

Equal character budgets give markedly unequal token lengths. This motivates the token-window
and character-aligned token-matched controls, rather than treating character length as a
complete control for model-visible sequence length.

## S4. All pilot protocol point estimates, n=300


| model | protocol | en | zh | ja | sw | km | te |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo-2 1B | char (paper) | 0.385 | 0.493 | 0.468 | 0.489 | 0.565 | 0.593 |
| OLMo-2 1B | token window | 0.381 | 0.511 | 0.492 | 0.504 | 0.521 | 0.511 |
| OLMo-2 1B | char, token-matched | 0.385 | 0.496 | 0.489 | 0.521 | 0.576 | 0.565 |
| Qwen3-0.6B | char (paper) | 0.426 | 0.491 | 0.438 | 0.456 | 0.492 | 0.493 |
| Qwen3-0.6B | token window | 0.394 | 0.494 | 0.450 | 0.475 | 0.456 | 0.433 |
| Qwen3-0.6B | char, token-matched | 0.426 | 0.501 | 0.447 | 0.479 | 0.505 | 0.472 |
| OLMo-2 1B, step 0 | char (paper) · untrained | 0.188 | 0.207 | 0.203 | 0.196 | 0.421 | 0.435 |
| OLMo-2 1B, step 0 | token window · untrained | 0.212 | 0.145 | 0.180 | 0.180 | 0.365 | 0.422 |
| OLMo-2 7B | char (paper) | 0.374 | 0.460 | 0.433 | 0.442 | 0.513 | 0.513 |
| OLMo-2 7B | token window | 0.348 | 0.496 | 0.438 | 0.449 | 0.450 | 0.447 |
| Qwen3-8B | char (paper) | 0.384 | 0.484 | 0.438 | 0.450 | 0.454 | 0.454 |
| Qwen3-8B | token window | 0.409 | 0.473 | 0.490 | 0.468 | 0.559 | 0.520 |


All rows above are bf16. Seed-1/2 results
for the OLMo token-window pilot remain in the full tables; the presentation above uses seed 0.

## S5. Final-layer hidden states (formerly in the main results)

![Final-layer geometry comparison: final-token hidden-state effective rank and centered logit effective rank on the same n=300 character-protocol histories.](figures/main/fig3_hidden_vs_logit.png)

The hidden/logit rank correlation remains 0.829 (p=0.042, 6 languages) for OLMo-2 1B and 0.029
(p=0.957) for Qwen3-0.6B. These are pilot measurements with unadjusted p-values; they do not
establish a general hidden/output geometry law. Mean cosine gives a different Qwen ordering
(en 0.53 vs. te 0.37), illustrating the dependence on the chosen geometry statistic. We do
not pair these n=300 hidden states with n=2000 logit ranks.

This comparison was moved out of the main results. The final-layer state is followed only by
the linear unembedding (no bias), so its effective rank largely restates the geometry of the
next-token logits after each history rather than testing an independent internal
representation. It is also taken at the end of the history, whereas the logit matrix is read
after the future. Layer-wise hidden states would be the informative comparison; they have not
been measured.

# Reproducibility and output audit

All 168 configured matrices have paired metadata, complete raw/centered spectra, low-rank
errors, and the three downsizing fits (with their spectra) in `results/summary_cache/`. The
aggregate output has 168 configured summary rows (plus fixed-48 seed-0 rows), 64 OLMo-only
correlation rows, and the diagnostic figures in `results/figures/`. The report table has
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
Data and raw matrices are gitignored; the per-run SVD summaries in `results/summary_cache/` are
committed. The report's figures can be redrawn from the report table and stored measurements
without repeating SVD. See `README.md` for setup and paths.

The implementation is checked by `verification/test_verification.py`, which runs on CPU with a tiny
model: a hand-computed matrix, full-vocabulary centering, future-only top-k selection, the sampling
rules for every protocol, and the SVD and column layout (see `verification/README.md`). The paper
reproduction on its own data and models is in `results/reproduction/README.md`; Result 2b compares
it with our Wikipedia draw.

# Reference

Golowich, N., Liu, A., and Shetty, A. (2025).
[Sequences of Logits Reveal the Low Rank Structure of Language Models](https://arxiv.org/abs/2510.24966).


# Supplement: 300 sampling seeds with fixed 48-token spans

![Distribution of raw α across 300 sampling seeds per language, with boxplots and all seed estimates. OLMo-2 1B, Wikipedia, exactly 48 tokens for each history and future, n=300, k=50, bf16.](figures/supp/S6_fixed48_alpha_300seeds.png)

This additional check uses sampling seeds 0–299 in each of six languages (1,800 matrices).
The checkpoint is held fixed: these are data-sampling replicates, not model-training seeds.
Each matrix has 300 histories and 300 futures, with exactly 48 tokens per span and k=50
selected next-token columns per future (matrix shape 300 × 15,000). Each article contributes
to one set only. Raw α uses the same spectral fit as the main report (largest singular value
excluded). This fixed-length protocol differs from the earlier 12–48-token
window protocol, so their estimates should not be pooled.

| Language | Mean α | Sample SD | Median α | Minimum α | Maximum α |
| --- | ---: | ---: | ---: | ---: | ---: |
| English (en) | 0.3901 | 0.0097 | 0.3897 | 0.3677 | 0.4405 |
| Swahili (sw) | 0.4463 | 0.0116 | 0.4458 | 0.4126 | 0.5092 |
| Japanese (ja) | 0.5038 | 0.0108 | 0.5033 | 0.4733 | 0.5421 |
| Chinese (zh) | 0.5216 | 0.0080 | 0.5216 | 0.5001 | 0.5453 |
| Khmer (km) | 0.5956 | 0.0129 | 0.5948 | 0.5585 | 0.6313 |
| Telugu (te) | 0.6456 | 0.0086 | 0.6460 | 0.6221 | 0.6674 |

The language medians follow en < sw < ja < zh < km < te. Sample SDs across seeds are
0.0080–0.0129; these describe sampling spread, not confidence intervals. Individual seed
estimates can depart substantially: English seed 122 has α=0.4405 (median 0.3897), Swahili
seed 14 has α=0.5092 (median 0.4458), and Khmer seed 290 has α=0.6313 (median 0.5948).
All values are retained. Their spectra and input samples have not been inspected here, so
this distribution alone does not establish whether the extremes reflect unusual sampled
content, spectral structure, numerical effects, or fit sensitivity.

Sources: [per-seed estimates](../results/seed_variability/fixed48_alpha_300seeds.csv),
[original figure PDF](../results/seed_variability/fixed48_alpha_300seeds.pdf),
[sampling script](../scripts/seed_variability.py), and
[plotting script](../scripts/plot_basic_seed_variability.py).
The 1,800 additional matrices are separate from the 168 configured runs audited above.

# Supplement: token-window sampling seeds, OLMo-2 1B (100) and 7B (10)

![Raw α across 100 sampling seeds per language, OLMo-2 1B, 12–48-token windows, n=300, k=50, bf16, 23 languages.](figures/supp/S6_token_window_alpha_100seeds.png)

![Raw α across 10 sampling seeds per language, OLMo-2 7B, same protocol, 23 languages.](figures/supp/S7_token_window_alpha_7b_10seeds.png)

These checks use the main token-window protocol at n=300 in 13 languages (the six main
languages plus ar, de, el, es, fr, ko, ru): 1,300 OLMo-2 1B matrices and 130 OLMo-2 7B matrices.
As above, seeds resample the data with the checkpoint fixed.

| model | en | fr | es | de | ru | ko | el | ja | te | ar | sw | zh | km |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo-2 1B, median of 100 | 0.376 | 0.400 | 0.411 | 0.413 | 0.414 | 0.475 | 0.486 | 0.486 | 0.493 | 0.497 | 0.507 | 0.512 | 0.513 |
| OLMo-2 7B, median of 10 | 0.350 | 0.371 | 0.380 | 0.374 | 0.376 | 0.423 | 0.417 | 0.437 | 0.443 | 0.435 | 0.455 | 0.505 | 0.456 |

English has the lowest α of all 13 languages in 96 of 100 OLMo-2 1B seeds (French or Spanish in
the other four) and in all 10 OLMo-2 7B seeds. Across-seed SDs are 0.008–0.014 (1B)
and 0.004–0.013 (7B). The two models order the languages similarly (Spearman ρ=0.96 between
medians); 7B α is 0.026–0.069 lower except for Chinese (0.512 vs. 0.505).

The ten languages added in §3b (so, zu, ha, yo, ka, hy, lo, my, si, am) were also run with 100
OLMo-2 1B seeds (1,000 matrices) and 10 OLMo-2 7B seeds (100 matrices). Seeds 0–4 reproduce the §3b trained values to within
0.0015. With all 23 languages, English remains the lowest in 96 of 100 seeds (French or Spanish in
the other four); yo is the highest in 76 seeds, so in 22, and ka in 2.

| OLMo-2 1B, 100 seeds | ha | hy | my | lo | am | zu | si | ka | so | yo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| median | 0.475 | 0.487 | 0.489 | 0.497 | 0.500 | 0.508 | 0.511 | 0.521 | 0.552 | 0.561 |
| SD | 0.007 | 0.012 | 0.012 | 0.012 | 0.023 | 0.008 | 0.011 | 0.018 | 0.008 | 0.009 |

Every seed of the ten added languages (≥0.451) lies above every seed of en, fr, es, de, and ru
(≤0.449). am and ka have the widest spread across seeds (SD 0.023 and 0.018).

| OLMo-2 7B, 10 seeds | am | si | ka | zu | lo | my | hy | ha | so | yo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| median | 0.437 | 0.474 | 0.479 | 0.480 | 0.487 | 0.490 | 0.490 | 0.495 | 0.512 | 0.529 |
| 7B − 1B | −0.063 | −0.036 | −0.042 | −0.028 | −0.010 | +0.001 | +0.004 | +0.020 | −0.040 | −0.032 |

With 7B, English is again the lowest in all 10 seeds and yo the highest in 9 (so in 1). Across all
23 languages the 1B and 7B medians agree less than within the 13 seed-study languages (Spearman
ρ = 0.74 vs. 0.96): ha, hy, and my do not decrease from 1B to 7B, while am drops by 0.063 and moves
from the upper middle to near el and ko. Across-seed SDs for the added languages are 0.006–0.012 (7B).

Sources: [1B per-seed estimates](../results/seed_variability/token_window_alpha_100seeds.csv) and
[added languages](../results/seed_variability/token_window_alpha_100seeds_extra.csv),
[7B per-seed estimates](../results/seed_variability/token_window_alpha_7b_10seeds.csv) and
[added languages](../results/seed_variability/token_window_alpha_7b_10seeds_extra.csv).

The seed figures use a common horizontal order: ascending mean raw α in the OLMo-2 1B,
n=300, 100-seed token-window reference. Other conditions retain that order rather than
sorting their own results. The order is only a display choice; estimates are unchanged.

# Supplement: n=2000 replication and language coverage

![Raw α at n=300 and n=2000, medians and observed min–max over seeds 0–9. All 23 reference language positions are shown; n=2000 has no points for am, lo and zu.](figures/supp/S15_n2000_seed_control.png)

The larger-matrix token-window check has ten OLMo-2 1B sampling seeds for each of 20
languages. Amharic (am), Lao (lo), and Zulu (zu) have no n=2000 results in this check.
Their n=300 data are retained, and their n=2000 positions remain blank. Missing values are
neither zeros nor interpolated estimates. Comparisons across sizes use only the 20 shared languages.

Using seeds 0–9 separately at each size, all 20 language medians increase by 0.003–0.085,
and their orderings have Spearman ρ=0.923. English is lowest in all ten n=2000 seeds.
Using all 100 n=300 seeds and ten n=2000 seeds, the correlation between language means is
ρ=0.935. These comparisons use different sampled texts at each size, not nested matrices.
They describe the tested languages and checkpoint, without establishing size stability
for am, lo or zu or asymptotic convergence.

## Sensitivity to excluding the three languages

We also recomputed the existing cross-language statistics after excluding am, lo and zu,
without changing the primary 23-language dataset. Selected n=300 five-seed-median
Spearman correlations are:

| association | all 23 languages, ρ (p) | remaining 20 languages, ρ (p) |
| --- | ---: | ---: |
| step-0 α vs. effective token types | −0.766 (0.000021) | −0.734 (0.000231) |
| training gain vs. effective token types | +0.678 (0.000379) | +0.615 (0.00390) |
| training gain vs. Common Crawl share | +0.074 (0.737) | +0.045 (0.850) |
| trained α vs. Common Crawl share | −0.618 (0.00169) | −0.693 (0.000701) |

The step-0 spectral separation between the low-diversity scripts and other languages,
and the separation in their training gains, survive the exclusion. The n=300 OLMo-2 1B
and 7B omnibus language tests remain significant, and none of the Holm-corrected decisions
for the 190 surviving language pairs changes in either model. The six main languages
are unaffected by the exclusion.

The exact exploratory significance pattern is not invariant: trained α versus byte-fragment
share changes from ρ=0.317 (p=0.140) to 0.445 (p=0.049), and trained α versus tokens per
character from ρ=0.389 (p=0.066) to 0.493 (p=0.027). These are unadjusted p-values across
multiple exploratory comparisons. Thus the main descriptive patterns survive, but it would
be incorrect to claim that every statistical conclusion is unchanged. We retain all 23
languages and state the reduced coverage of the n=2000 control explicitly.

Source: [sensitivity results](../results/tables/language_subset_sensitivity.csv), generated by
[language_subset_sensitivity.py](../scripts/report/language_subset_sensitivity.py).

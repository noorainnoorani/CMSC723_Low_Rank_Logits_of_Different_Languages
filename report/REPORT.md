---
title: "Does the Dimensionality of LLM Output Behavior Differ Across Languages? — Pilot Report"
date: "2026-10-08"
---

# Summary

We built the extended logit matrices of Golowich et al. (2025) for two small open models
(OLMo-2 1B, Qwen3-0.6B-Base) in six to seven languages, then fit the power-law exponent α of their
singular values. Larger α means faster decay, i.e. a more nearly low-rank matrix. The proposal
hypothesised that lower-resource languages give more low-rank logit matrices.

**Outcome: the hypothesis is partly supported, but not in the form the proposal stated.**

1. **The proposal's protocol makes the hypothesis look true for the wrong reason.** With lengths
   controlled in *characters*, as the proposal and the paper do, OLMo's α rises from 0.46 (en) to
   0.68 (te). The ordering follows the mean token count per history almost exactly. When token counts
   are equalised, the spread among non-English languages shrinks from 0.13 to 0.03 (OLMo, token
   window).
2. **One effect survives every control, clearly in OLMo and weakly in Qwen: English has the lowest
   α.**
   - **OLMo:** English is below every other language under every protocol and on both corpora. The
     gap to the nearest language is 0.03 (PolyMath) to 0.11 (token window, stable across three seeds).
     Subsampling and seed SDs are 0.004 to 0.02.
   - **Qwen3:** English is below the non-English *mean* everywhere (by 0.03 to 0.06), but is tied with
     sw (char protocol) and th (PolyMath).
   - **Origin:** the effect is learned. An untrained OLMo has nearly the same α (about 0.22) for en,
     zh, ja and sw.
3. **The high α of Telugu and Khmer is mostly an input artefact, not a training artefact.** It is
   already present in the untrained model (te 0.53, km 0.50 vs. 0.22 for the other languages). It
   tracks how badly the tokenizer covers the script: te uses 492 token types vs. 5,136 for English.
4. **Language "resource level" must be model-specific.** A Common Crawl share is the wrong
   covariate for an English-centric model like OLMo. We replaced it with a direct measure: bits needed
   to encode the same parallel PolyMath question. On content-matched PolyMath matrices, α tracks it for
   OLMo (Spearman ρ = 0.75, p = 0.05, 7 languages) but not for the multilingual Qwen3 (ρ = 0.32,
   p = 0.48).
5. **The link to hidden-state geometry holds for OLMo only.** On the same samples, the effective
   rank of the logit matrix and that of final-layer hidden states order the languages similarly for
   OLMo (ρ = 0.83, p = 0.04). They do not for Qwen3 (ρ = 0.26, p = 0.62). The hidden states alone show
   the same two components as α: the te/km deficit is present at initialisation, and the
   English-vs-rest deficit appears with training.

Everything below is at n = 300 histories × 300 futures (k = 50), far below the paper's n = 10⁴. All
numbers are pilot-scale.

# Setup

| | |
|---|---|
| Models | OLMo-2 1B (`allenai/OLMo-2-0425-1B`, plus its step-0 checkpoint), Qwen3-0.6B-Base |
| Data | Wikipedia 20231101 (en, zh, ja, sw, te, km); PolyMath (en, zh, ja, th, bn, sw, te; parallel) |
| Matrix | 300 histories × (300 futures · top-50 tokens); PolyMath 250 × 250·50 |
| Sampling | paper App. A.1.1: a random 200-char window split at l ~ U[50, 200]; history = prefix, future = suffix |
| Exponent | weighted LS of log σᵢ on log(i/n), log((n−i)/n), weights 1/i, σ₁ excluded (as in the paper) |
| Hardware | one RTX 5070 (12 GB), fp32, about 12 GPU-hours in total |

Length protocols compared (Wikipedia):

- **char (paper)**: 50 to 200 characters for every language. This is what the proposal specified.
- **token window**: a window of 12 to 48 tokens of each model's own tokenizer, split anywhere.
- **char, token-matched**: the character range is rescaled per language so that the mean history
  length in tokens equals English's. Splits stay on character boundaries.
- **untrained**: the same samples fed to OLMo-2 1B at step 0.

# Results

![α by language under each protocol. Error bars: SD over 20 random half-size submatrices.](figures/main/fig1_alpha_by_protocol.png)

**α (Wikipedia, seed 0)**

| model | protocol | en | zh | ja | sw | km | te |
|---|---|---|---|---|---|---|---|
| OLMo-2 1B | char (paper) | **0.462** | 0.575 | 0.543 | 0.549 | 0.642 | 0.680 |
| | token window | **0.459** | 0.585 | 0.574 | 0.564 | 0.595 | 0.580 |
| | char, token-matched | **0.462** | 0.580 | 0.576 | 0.580 | 0.668 | 0.654 |
| | char · untrained | 0.218 | 0.240 | 0.236 | 0.228 | 0.501 | 0.528 |
| | token window · untrained | 0.244 | 0.178 | 0.210 | 0.212 | 0.431 | 0.501 |
| Qwen3-0.6B | char (paper) | **0.508** | 0.578 | 0.528 | 0.510 | 0.575 | 0.583 |
| | token window | **0.477** | 0.573 | 0.534 | 0.536 | 0.532 | 0.512 |
| | char, token-matched | **0.508** | 0.581 | 0.534 | 0.535 | 0.591 | 0.564 |

Variability:

- **Subsampling.** Refitting on 20 random 212 × 212 submatrices gives SDs of 0.003 to 0.018.
- **Seeds.** Three independent seeds (OLMo, token window) differ by at most 0.04 (te). For English
  the range is 0.450 to 0.459.
- **Conclusion.** In OLMo the English gap is about 10 SDs. In Qwen3 it is 2 to 5 SDs against the
  nearest language, and zero against sw (char) and th (PolyMath). Differences among non-English
  languages below about 0.03 are not resolved.

**Content-matched comparison (PolyMath).** The same questions are cut at the same relative position
in every language. English is the lowest for OLMo (0.630 vs. 0.658 to 0.765). For Qwen it is tied
lowest (0.606 vs. th 0.604 and sw 0.609). Bengali and Telugu are the highest in both models (OLMo
0.731 / 0.765; Qwen 0.700 / 0.666). α is about 0.15 higher on PolyMath than on Wikipedia
for every language, so **domain moves α more than language does**.

![α on PolyMath vs. the bits each model needs to encode the same parallel question.](figures/main/fig2_alpha_vs_competence.png)

**Model-specific competence.** We report mean bits to encode one of 100 shared PolyMath questions
(lower is better).

| | en | zh | ja | th | bn | te | sw |
|---|---|---|---|---|---|---|---|
| OLMo-2 1B | 222 | 379 | 457 | 530 | 589 | 636 | 705 |
| Qwen3-0.6B | 191 | 244 | 307 | 337 | 430 | 508 | 761 |

Swahili is the language each model handles worst. Yet Swahili has an unremarkable α in both models
(PolyMath: OLMo 0.684, Qwen 0.609). This is the clearest counterexample to a monotone
"less competence → lower rank" relation.

![Logit-matrix vs. final-layer hidden-state effective rank, both on the histories of the char (paper) runs.](figures/main/fig3_hidden_vs_logit.png)

**Hidden-state geometry.** We measured the effective rank of the final-token hidden states over the
same 300 histories.

| | en | zh | ja | sw | km | te |
|---|---|---|---|---|---|---|
| OLMo-2 1B | 247 | 221 | 221 | 207 | 200 | 194 |
| OLMo-2 1B, step 0 | 285 | 283 | 283 | 284 | 252 | 237 |
| Qwen3-0.6B | 230 | 214 | 206 | 189 | 184 | 193 |

At initialisation only te and km stand out. After training, English separates from everything else.
For OLMo the logit-matrix effective rank follows the same ordering. For Qwen3 it does not: Swahili
has the second-lowest hidden-state rank (189) but ties English for the highest logit-matrix rank
(235). Mean cosine similarity, the measure used by
Meyer et al., agrees for OLMo (en 0.30 vs. 0.44 to 0.65) but **not** for Qwen (en 0.53, te 0.37), so
the "anisotropy" reading depends on the statistic chosen.

**Why te and km look low-rank before any training.** These are the input statistics under the OLMo
tokenizer, for 600 samples per language.

| | en | zh | ja | sw | km | te |
|---|---|---|---|---|---|---|
| distinct token types | 5136 | 2750 | 2136 | 3002 | 1106 | 492 |
| distinct final tokens of futures | 244 | 217 | 196 | 219 | 68 | 57 |

Byte-level fallback leaves very few distinct token types for these scripts. Futures therefore end on
a few dozen tokens, many columns of the matrix are near-duplicates, and the spectrum decays fast
regardless of what the model has learned.

# What this means for the proposal

1. **Character-length control is not enough.** The proposal argued that controlling length in
   characters would "minimize the impact of differences in sequence length". In practice it gives
   Telugu histories 7× more tokens than English ones (206 vs. 30), and token count alone reproduces
   most of the apparent resource effect. Any comparison needs at least the token-matched protocol and
   an untrained-model baseline.
2. **The tokenizer is a confound that the proposal did not name.** Script coverage of the vocabulary
   (byte fallback) shapes the logit matrix before training. It correlates with resource level because
   tokenizers are trained on high-resource text, so "low-resource languages are lower-rank" and
   "badly tokenized languages are lower-rank" cannot be separated by observing trained models alone.
   The step-0 baseline is the cheapest way to separate them.
3. **"Resource level" needs a model-specific definition.** For OLMo-2 (English-filtered data) zh and
   ja are effectively low-resource. A per-model, content-matched competence measure (bits on parallel
   text) is a better covariate than Common Crawl or Wikipedia size.
4. **The cross-language effect is smaller than the effects of domain and matrix size.** α moves by
   about 0.15 between Wikipedia and PolyMath. It also moves by about 0.07 between n = 75 and n = 300
   for English, while staying flat for Swahili (supplementary S2). Comparisons must fix both, and the
   paper's α ≈ 0.5 reference is only meaningful at its own scale.
5. **A more defensible hypothesis.** Training makes the model's output behaviour in its dominant
   language higher-dimensional, i.e. less compressible, than in other languages. This is strong for
   the English-centric OLMo and weaker for the multilingual Qwen3. Beyond that, the evidence for a
   graded, resource-proportional effect is weak. It is suggestive for OLMo on parallel text and absent
   for Qwen3.

# Limitations and next steps

- **Scale.** n = 300 vs. the paper's 10⁴, two models, and at most 1.7B parameters (fp32 on 12 GB).
  Gated models (Llama 3.2, Gemma 3), the 7B models and Mamba were not run. The Mamba kernels do not
  build against the local CUDA 13 toolkit.
- **Single dataset sample per language** for most cells. Seed replicates exist only for OLMo
  (token window).
- **Khmer is not in PolyMath,** so the parallel-text analysis covers seven other languages.
- **Next steps.**
  1. Run the untrained baseline for Qwen and on PolyMath.
  2. Regress α on (model competence, tokenizer coverage), using training checkpoints to trace when
     the English gap opens.
  3. Repeat at n ≥ 2,000 with bf16, which the supplementary check shows is adequate for α and about
     2.6× faster.

# Supplementary: how the experimental choices were made

## S1. Numeric precision

![Reduced-precision error vs. the fp32 spectrum, with the top-k columns fixed to the fp32 selection.](figures/supp/S1_precision.png)

**Decision taken: fp32.** In the first check, bf16 appeared to change the matrix by about 7% and TF32
by about 3.5%. Those numbers were comparable to the tail singular values we wanted to measure, so all
runs used fp32.

**Correction found during this report.** That first comparison selected the top-k columns separately
under each precision, so near-tied tokens swapped places. Most of the apparent "error" was a column
permutation. With the columns fixed to the fp32 selection (figure above):

| | relative error | α | seconds |
|---|---|---|---|
| TF32 | 0.03% | unchanged to 3 decimals | 61 |
| bf16 | 0.42% | unchanged to 3 decimals | 38 |
| fp32 | — | — | 98 |

Timings were measured while another job shared the GPU, so only their ratios are meaningful. The
bf16 error spectrum stays below the signal everywhere, though its top singular value reaches 33% of
the smallest signal singular value. **Lesson: fp32 was over-cautious.** bf16 would have given the
same α at 2.6× the throughput, which matters for scaling n. Top-k selection itself is
precision-sensitive, so the column set should be computed once and reused.

**KV-cache shortcut.** Each history is encoded once and its cache is replicated across futures. In
fp32 this matches full recomputation to a maximum absolute difference of 1.5 × 10⁻⁴ in the logits.

## S2. Matrix size n

![Left: α of downsized submatrices (paper's |H|/√i, |F|/√i scheme). Right: measured cost at n = 300 extrapolated as n².](figures/supp/S2_size_and_cost.png)

The cost grows as n². For OLMo-2 1B in fp32 we measured 8 min for English and 31 min for Telugu at
n = 300, so the paper's n = 10⁴ would take about 150 to 570 GPU-hours per (model, language). We
therefore chose n = 300. Downsizing shows that α depends on n (English: 0.39 at n = 75 → 0.46 at
n = 300) and does so differently per language (Swahili is flat at 0.55). That is why every comparison
in the report holds n fixed.

## S3. Number of columns per future, k

![α as a function of k (the first k′ of the stored top-50 columns).](figures/supp/S4_k_sensitivity.png)

Between k = 5 and k = 50, α changes by at most 0.018 for en, zh, ja and sw. It changes more for the
byte-fallback scripts (te 0.027, km 0.045), where it decreases slightly as k grows. Language orderings
are the same at every k, so k = 50 (the paper's value) was kept.

## S4. Length control

![Equal character budgets give very different token counts per language.](figures/supp/S5_length_control.png)

This figure motivated the token-window and token-matched protocols in the main results. A first
token-window variant split windows at arbitrary token positions. It could leave a future ending in
the middle of a multi-byte UTF-8 character, where the next token is nearly deterministic. The
char-aligned, token-matched protocol was added to remove that artefact. Both are reported, and they
agree on the English gap.

## S5. Log of plan-do-check-act iterations

| # | Plan / hypothesis | Check | Act |
|---|---|---|---|
| 1 | Reproduce paper on English | α = 0.46 at n = 300 (paper ≈ 0.54 at n = 10⁴; α grows with n) | Accept, fix n across languages |
| 2 | Char-length sweep, 6 languages | α ordered as resource level, ρ = −0.71 with Common Crawl share | Suspect token count (orders identically) |
| 3 | Token-window control | Non-English spread collapses, English gap remains | Look for artefacts in the control |
| 4 | Futures may end mid-character | Confirmed for byte-fallback scripts | Add char-aligned, token-matched protocol |
| 5 | Is the effect learned? | Untrained OLMo: te/km already high, others flat | Measure tokenizer coverage → explains te/km |
| 6 | Common Crawl share is not model-specific | Bits on parallel PolyMath; OLMo ρ = 0.75, Qwen ρ = 0.32 | Report as model-dependent |
| 7 | Hidden-state link (proposal's motivation) | Effective ranks agree; mean cosine disagrees for Qwen | Report both statistics |
| 8 | Precision choice re-audited | Original bf16 "error" was a top-k column mismatch | Corrected; bf16 suffices |
| 9 | Code review before release | Fig. 3 compared hidden states with logit matrices from a different protocol | Same samples on both sides; Qwen ρ drops from 0.77 to 0.26, claim restricted to OLMo |

# Reproducibility

Code, configuration and per-run metadata are in this repository. See the tutorial in the README.

```bash
uv run python scripts/prepare.py        # models + cached text (data/)
uv run python scripts/run_matrices.py   # all matrices (~12 GPU-hours, RTX 5070, fp32)
scripts/run_measurements.sh             # hidden states, competence, tokenizer coverage
scripts/make_report.sh                  # every table and figure in this report, and this PDF
```

The raw matrices (`results/matrices/*.npy`, about 18 MB each) are gitignored. They can be rebuilt
from the cached text, which reproduces the samples of every Wikipedia run exactly.

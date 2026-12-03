# Appendix: experimental and numerical details

This appendix specifies the implementation used for the completed experiment grid in the
[main report](REPORT.md#experimental-methods). Matrix notation is defined in
[Matrix and definitions](REPORT.md#matrix-and-definitions).

- [A1. Sampling and length controls](#a1-sampling-and-length-controls)
- [A2. Matrix construction](#a2-matrix-construction)
- [A3. SVD and spectral statistics](#a3-svd-and-spectral-statistics)
- [A4. Low-rank approximation and restricted KL](#a4-low-rank-approximation-and-restricted-kl)
- [A5. Uncertainty and comparisons](#a5-uncertainty-and-comparisons)
- [A6. Auxiliary measurements](#a6-auxiliary-measurements)

## A1. Sampling and length controls

The implementation is in [data.py](../src/lrm/data.py) and
[runs.py](../src/lrm/runs.py). Wikipedia uses `wikimedia/wikipedia`, snapshot `20231101`,
with a seeded streaming shuffle and a buffer of 10,000 articles, or its locally cached order.
Articles shorter than 400 characters are skipped. Each accepted article contributes either a
history or a future, with seeded random assignment subject to the requested set sizes.

### Character windows

Whitespace is collapsed and stripped. A window start is sampled uniformly from positions
allowing a 200-character window, then a split position is drawn uniformly from the integers
50 through 200 inclusive. The prefix is the history candidate and the suffix is the future
candidate. Only the assigned side is retained; empty candidates are discarded.

If a window starts inside an article and has a space within its first 20 characters, its start
moves to just after that space. A split moves to the nearest space or the window's end when
that boundary is within 15 characters. The resulting pieces are stripped. Consequently,
50–200 describes the sampled split range, rather than a strict bound on every realized length.
For rescaled windows the start and split tolerances scale with the maximum window length.

### Token windows

After whitespace normalization, a seeded random character offset selects up to 3,000
characters from an eligible article. This excerpt is encoded without added special tokens.
A 48-token window is drawn from the encoded excerpt, skipping its first token; the excerpt
must have at least 50 tokens. The split position is sampled uniformly from integers 12 through
48 inclusive. Empty future candidates are discarded. These token IDs are used directly for
matrix construction, so decoding for metadata does not change the model inputs.

### Character-aligned token matching

For a model and seed, the character-protocol metadata supplies each language's ratio
τ_l = (total history tokens) / (total realized history characters). With r_l = τ_en / τ_l,
the rescaled character range is

$$
l_{\min}=\max(4,\operatorname{round}(50r_l)),\qquad
l_{\max}=\max(12,\operatorname{round}(200r_l)).
$$

The code uses Python's `round` and the resulting range is stored in each run's JSON metadata.
This controls expected token length approximately, rather than matching every pair of samples.
English reuses its existing character-protocol matrix at the corresponding size and precision.

### Parallel PolyMath

The four levels `low`, `medium`, `high`, and `top` provide 500 questions per language.
Language codes are removed from problem IDs before sorting and shuffling. The same seeded
order assigns the first 250 IDs to histories and the next 250 to futures in every language.
One split fraction per problem is sampled uniformly from [0.25, 0.9]; its character position
is rounded and can move to a nearby space within 10% of the question length. Question texts
are whitespace-normalized. This preserves shared problem identities and approximate relative
positions, while actual token counts can still differ across languages and tokenizers.

## A2. Matrix construction

See [model.py](../src/lrm/model.py), [matrix.py](../src/lrm/matrix.py), and
[experiments.py](../src/lrm/experiments.py). Models run in evaluation mode without gradients.
The document prefix b is a single BOS token when available, otherwise an EOS token when
available, otherwise empty. Text-based protocols encode histories and futures separately,
without automatically added special tokens; ⊕ in the matrix definition concatenates these
token lists. This need not equal tokenizing the concatenated text in one call.

For each future f_j, top-k selection evaluates b ⊕ f_j. Each matrix row then evaluates
b ⊕ h_i ⊕ f_j for every future and retains the same selected tokens. Logits are converted to
float32 and restricted to the first `len(tokenizer)` vocabulary entries before their
vocabulary mean is subtracted. Centering logits gives the same scores as subtracting the
vocabulary mean of log probabilities, because the softmax normalizer is a constant over tokens.

The array is built with shape (|H|, |F|, k), then flattened to (|H|, |F|k). In one-based
notation, column (j−1)k+t corresponds to z_(j,t). Futures retain their sampled order and
selected tokens retain descending top-k order. Repeated token identities in different futures
occupy separate columns because their conditioning continuation differs.

For each history–batch evaluation, the history's key/value cache is computed once and shared
across that batch of futures. Futures are processed in length order, with defaults of at most
64 futures and a nominal 6,000-token budget per batch; outputs are restored to their original
column positions. These are memory controls, and workers can override them. Right-padding is
masked, and scores are taken at the last non-padding position. The precision and shortcut
calibration is reported in [report S1](REPORT.md#s1-precision).

Every run uses bfloat16 forward passes. The 72 small-model pilot runs were first built in
float32 and later rebuilt in bfloat16 so no comparison mixes precisions; the float32 runs are
kept under `results/matrices/fp32_pilot/` for the precision comparison. Stored arrays are
float32. Ordinary runs choose their own top-k sets; the fixed-column
precision calibration is a separate check. Run JSON files preserve settings, selected token
IDs, lengths, and elapsed construction time.

## A3. SVD and spectral statistics

All formulas below follow [analysis.py](../src/lrm/analysis.py). For either L or its
history-centered version Lᶜ, singular values are ordered from largest to smallest and scaled by

$$
s_i=\frac{\sigma_i}{\sqrt{|H|\,|F|\,k}}.
$$

The spectrum uses `numpy.linalg.svd(M.astype(numpy.float64), compute_uv=False)`.
For low-rank reconstruction the same float64 conversion is followed by a reduced SVD with
`full_matrices=False`, which also returns singular vectors. No randomized or iterative
truncated-SVD approximation is used. The underlying numerical backend is supplied by the
installed NumPy build. Column means and Lᶜ are formed from the stored float32 matrix before
the SVD conversion; converting to float64 does not recover precision lost during construction.

### Fitted decay exponent

Following Golowich et al. (2025, App. A.1.1), the largest singular value is dropped and the
remaining nonzero values are renumbered s₁ ≥ … ≥ s_{n−1}, where n is the number of nonzero
singular values. The implementation then solves the weighted least-squares problem

$$
\min_{c,\alpha,\beta}
\sum_{i=1}^{n-1}\frac{1}{i}
\left[\log s_i-c+\alpha\log(i/n)-\beta\log((n-i)/n)\right]^2.
$$

The intercept and the two log covariates are solved jointly using `numpy.linalg.lstsq`.
Multiplying the design matrix and response by √(1/i) implements the weights. β accommodates the
tail drop-off, so the smallest nonzero singular value is kept. Zero singular values are excluded
before renumbering: history centering removes one dimension, so Lᶜ always has one structural zero
(dropped explicitly, since its round-off can be as large as 10⁻³ of its neighbour), and duplicate
histories leave exact zeros (below 10⁻¹⁰ σ₁) in a few Telugu n=2000 matrices. An earlier version
also excluded the smallest singular value of L and did not renumber after dropping σ₁, which raised
raw α by 0.01–0.09 (mean 0.06). The reported α is the
negative coefficient on log(i/n). Raw and centered α are fitted separately. Larger α means
faster fitted decay under this model, rather than a literal count of dimensions.

### Effective rank and energy rank

Effective rank uses singular values, rather than their squares:

$$
p_i=\frac{s_i}{\sum_j s_j},\qquad
r_{\mathrm{eff}}=\exp\!\left(-\sum_{i:p_i>0}p_i\log p_i\right).
$$

For q∈{0.90, 0.99}, energy rank is the smallest r satisfying
Σ_(i≤r) s_i² / Σ_i s_i² ≥ q. The first-component share is s_1² / Σ_i s_i².
Uniform normalization of the spectrum changes neither these ratios nor effective rank;
in the fitted model it is absorbed by the intercept.

## A4. Low-rank approximation and restricted KL

Given the raw matrix's reduced SVD L=U diag(σ) Vᵀ, the rank-r approximation is

$$
L_r=\sum_{i=1}^{r}\sigma_i u_i v_i^{\mathsf T}.
$$

It minimizes Frobenius reconstruction error at rank r.
The evaluated ranks are 1, 2, 5, 10, 20, 50, 100, and 200, stopping if r exceeds the number
of singular values. The approximation is applied to L, rather than Lᶜ.

For each history i and future j, define P_(i,j) as the softmax of its k original entries and
Q_(i,j) as the softmax of the corresponding reconstructed entries. The reported loss is

$$
\frac{1}{|H|\,|F|}\sum_{i,j}\sum_{t=1}^{k}
P_{i,j,t}\log\frac{P_{i,j,t}}{Q_{i,j,t}}.
$$

Natural logarithms give nats. A stable log-softmax subtracts the block maximum before
exponentiation. Each block uses the original fixed candidate set; tokens are not reselected
after reconstruction. This conditions both distributions on those candidates and does not
measure probability mass outside them. The cache also stores relative Frobenius error
‖L−L_r‖_F / ‖L‖_F. See `low_rank_errors` in [analysis.py](../src/lrm/analysis.py).

## A5. Uncertainty and comparisons

**Subsampling spread.** Each of the 72 small-model pilot matrices (bf16) has 20 stored replicates,
with their spectra in `results/summary_cache/subsample/`. For each
replicate, `subsample_stats` selects round(|H|/√2) histories and round(|F|/√2) futures
without replacement, keeping all k token columns for each selected future. This retains
approximately half the matrix entries. Raw α, centered α, and centered effective rank are
recomputed, with column means recomputed within the submatrix. The subsampling RNG has seed 0.
Report error bars use the population SD across the 20 α estimates (`ddof=0`), rather than a
standard error or confidence interval. Overlapping submatrices are not independent data runs.

**Independent seeds.** Seeds 0, 1, and 2 were run only for the OLMo-2 1B token-window n=300
configuration across six languages in the original grid; other grid configurations use seed 0.
A separate fixed-48-token check uses seeds 0–299 per language for OLMo-2 1B, n=300, k=50,
bf16 (1,800 additional matrices). Both histories and futures are exactly 48 tokens, unlike
the original 12–48-token windows. Its raw-α distributions and sample SDs are reported at
the end of [REPORT.md](REPORT.md#supplement-300-sampling-seeds-with-fixed-48-token-spans).
Further checks use the 12–48-token windows at n=300 in 13 languages: seeds 0–99 for OLMo-2 1B
(1,300 matrices) and seeds 0–9 for OLMo-2 7B (130 matrices). These are sampling seeds with a fixed checkpoint, not training seeds.
The same 12–48-token windows at n=2000 use seeds 0–9 for OLMo-2 1B in 20 languages (200 matrices). Lao, Amharic,
and Zulu are excluded there: each window takes one article of at least 400 characters, so n=2000 needs 4,000 such
articles, and these Wikipedias have 2,368 (lo), 3,290 (am), and 1,893 (zu). Using every article would also leave
the seeds with nearly the same article set. All three are included in the n=300 checks. No new subsampling
uncertainty is attached to the 58 n=2000 matrices. Pilot SDs are mapped to matching run tags,
not transferred to other sizes or checkpoints; see
[report_figs.py](../scripts/report/report_figs.py).

**Leading submatrices.** Factors d∈{2, 4, 8} retain the first round(|H|/√d) histories and
round(|F|/√d) futures, keeping all k token columns. Each gets a new raw-α fit. These are
deterministic size checks with approximately 1/d of the entries, separate from the random
subsampling procedure.

**Resource correlations.** [analyze.py](../scripts/report/analyze.py) groups seed-0 OLMo-2 runs
(trained and step 0) by protocol, checkpoint, and n; Qwen3 is excluded because its training-data
language mix is not public. For groups with at least four languages, `scipy.stats.spearmanr`
compares log configured Common Crawl share with raw α, centered α, centered effective rank,
and rank-10 restricted KL. It does not add the reused English token-matched reference.
The completed grid yields 64 tests. P-values are the function's unadjusted outputs; no
multiple-testing correction or language-permutation test is applied. Corpus proxies are in
[languages.yaml](../configs/languages.yaml) and are not model-specific training-mixture shares.

## A6. Auxiliary measurements

**Parallel-question coding cost.** [parallel_bits.py](../scripts/measure/parallel_bits.py)
selects every fifth ID from the sorted intersection of PolyMath problem IDs across languages,
giving 100 shared questions. For each small trained model it sums autoregressive negative log
probabilities of each complete question, divides by log(2), and averages across questions.
This is total bits per question, rather than bits per token or an answer-accuracy score. It
controls question identity while allowing translated length and tokenization to affect coding cost.

**Hidden-state geometry.** [hidden_geometry.py](../scripts/measure/hidden_geometry.py) uses
seed-0 n=300 character-protocol Wikipedia histories and float32 forward passes. Final-layer
representations exclude the document prefix. The plotted effective rank uses one final-token
vector per history, subtracts their mean vector, and applies the singular-value entropy
definition in A3. Additional stored metrics use up to 20,000 token vectors per language,
sampled-pair cosine similarity, and participation ratio (Σ_i σ_i²)² / Σ_i σ_i⁴. The report
pairs these measurements with the matching pilot logit configurations, rather than n=2000
matrices. Large-model auxiliary measurements are not included.

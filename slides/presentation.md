---
marp: true
theme: default
paginate: true
math: mathjax
style: |
  section { font-family: Arial, sans-serif; font-size: 25px; color: #172b45; padding: 48px 64px; }
  h1 { color: #163c70; font-size: 1.55em; }
  h2 { color: #2464a0; }
  strong { color: #a44927; }
  table { font-size: 0.72em; }
  footer { font-size: 12px; }
  .small { font-size: 0.7em; }
  .figure { text-align: center; }
---

# Does LLM output dimensionality differ across languages?

Extended logit matrices and a multilingual comparison

Golowich, Liu & Shetty (2025) / Our experiments

---

# Outline

1. **Original paper**: question, models, data, and matrix construction
2. **Our experiments**: multilingual comparisons and controls
3. **Results**: length, scale, initialization, metrics, and parallel data

---

# Original paper: question and findings

- Is there low-dimensional structure in predictions **after different continuations**, beyond single-token predictions?
- Collect predictions for different histories into a matrix; analyze its spectrum and low-rank approximations
- Approximate low-rank structure appears across multiple models and datasets
- The paper also explores generation using linear combinations of predictions from unrelated histories

<span class="small">Source: Golowich, Liu & Shetty, [Sequences of Logits Reveal the Low Rank Structure of Language Models](https://arxiv.org/abs/2510.24966), 2025, §1–3.</span>

---

# Original paper: models and data

- Models: OLMo-1B / 7B, Llama-1B, Mamba-1.4B, Gemma-1B
- An **untrained step-0** OLMo-1B checkpoint is also evaluated
- Data: wiki, arXiv and StarCoder from OLMo mix; math from Dolmino mix; C4
- Main-text spectrum figures use **OLMo mix wiki**
- Histories and futures are sampled from different documents

<span class="small">Source: original paper §3.1 and Appendix A.1.1. Model names follow the paper.</span>

---

# Original paper: sampling histories and futures

1. Randomly sample documents (using a streaming buffer for larger datasets)
2. Sample a contiguous **200-character window** from each document
3. Draw a split position ℓ between 50 and 200 characters; round to a word boundary
4. Keep the prefix for history documents, the suffix for future documents
5. Combine histories and futures from different documents

<span class="small">The main spectrum experiment uses approximately 10,000 of each; empty futures are discarded. Shuffling selects documents: tokens inside documents are not shuffled in the standard matrix.</span>

---

# Defining the extended logit matrix

Let the vocabulary-centered next-token score be

$$\ell(z\mid x)=\log P(z\mid x)-\frac{1}{|V|}\sum_{v\in V}\log P(v\mid x)$$

Then each entry of the matrix is

$$L_{h,(f,z)}=\ell(z\mid h\oplus f)$$

- Rows: histories $h$; columns: pairs of future $f$ and token $z$
- $f$ is an input continuation; we measure the prediction **after $h\oplus f$**
- The full theoretical matrix includes the entire vocabulary

---

# What does the matrix look like?

| **History ↓ / Future + next token →** | **$f_1$, $z_{1,1}$** | **$f_1$, $z_{1,2}$** | **…** | **$f_2$, $z_{2,1}$** | **…** |
| --- | --- | --- | --- | --- | --- |
| **$h_1$** | $\ell(z_{1,1}\mid h_1\oplus f_1)$ | $\ell(z_{1,2}\mid h_1\oplus f_1)$ | … | $\ell(z_{2,1}\mid h_1\oplus f_2)$ | … |
| **$h_2$** | $\ell(z_{1,1}\mid h_2\oplus f_1)$ | $\ell(z_{1,2}\mid h_2\oplus f_1)$ | … | $\ell(z_{2,1}\mid h_2\oplus f_2)$ | … |
| **…** | … | … | … | … | … |

- **One row = one history** $h_i$; **one column = one pair** $(f_j, z_{j,t})$
- Each future $f_j$ contributes **50 columns**, one per selected next token $z_{j,t}$
- A cell scores that token **after the combined input** $h_i\oplus f_j$

<span class="small">Example: $n=2000$ histories × 2000 futures × 50 tokens gives a matrix of 2000 rows × 100,000 columns. Token sets may differ between futures.</span>

---

# Constructing the matrix: select top-k columns

<div class="figure">

![width:1050px](figures/matrix-workflow.drawio.svg)

</div>

- For each $f$, use **$f$ alone** to select the top $k=50$ next tokens
- Keep these candidates fixed across histories; score every $h, f$ combination
- If $|H|=|F|=n$, the matrix has shape **$n\times 50n$**

<span class="small">Diagram shows our Wikipedia implementation. The original paper uses the same top-k principle. See report Appendix A2 for prefix handling and implementation details.</span>

---

# How do we measure low-rank structure?

<div class="figure">

![height:300px](figures/paper-fig2-olmo7b.svg)

</div>

- Singular values decay approximately as $\sigma_i\approx C i^{-\alpha}$; larger α means faster decay
- Original paper: OLMo-7B spectrum, **α ≈ 0.536**; curves compare matrix sizes
- Also compare a rank-$r$ approximation with the original predictions using KL divergence

<span class="small">Figure 2 from [Golowich, Liu & Shetty (2025), §3.1](https://arxiv.org/html/2510.24966v1). α is a fitted descriptive statistic, not itself a dimension count.</span>

---

# Partial reproduction: OLMo-2 1B on wiki

<div class="figure">

![height:300px](../results/figures/reproduction_olmo1b.png)

</div>

<span class="small">**Left:** singular value vs. index; **right:** rank vs. KL over selected top-50 tokens. Colors show the full matrix and nested leading submatrices. 10,000 histories, 9,929 futures, bf16, seed 0.</span>

- The full-matrix paper-style fit gives **α = 0.526**; the paper reports **0.561**. The gap remains unexplained.
- KL falls from **0.251** at rank 10 to **0.084** at rank 500. Step 0 and other models are not yet complete.

<span class="small">Different sampling and implementation choices limit direct comparison; see [reproduction details](../results/reproduction/README.md). Paper: [Figure 6](https://arxiv.org/html/2510.24966v1).</span>

---

# Our experiments: question and scope

**Are lower-resource languages closer to low rank?**

| Component | Setting |
| --- | --- |
| Trained models | OLMo-2 1B / 7B, Qwen3-0.6B / 8B Base |
| Untrained | OLMo-2 1B at step 0 |
| Wikipedia | en, zh, ja, sw, km, te (20231101) |
| PolyMath | en, zh, ja, th, bn, sw, te; shared questions |
| Scale | 168 matrices, $k=50$; main comparison at $n=2000$ |

<span class="small">Wikipedia languages: English, Chinese, Japanese, Swahili, Khmer, Telugu. Matrix definition and top-k selection follow the original paper.</span>

---

# Our experiments: comparison controls

| Protocol | What it controls |
| --- | --- |
| char | Character windows following the original paper |
| token window | 48-token window per model, split at 12–48 tokens |
| token-matched | Character windows rescaled to approximate English mean token length |
| PolyMath | Shared problem IDs and relative split positions across languages |
| step 0 | Whether language differences exist before training |

<span class="small">Wikipedia uses a seeded shuffled document stream (buffer 10,000); each document contributes a history or a future. PolyMath histories and futures come from different questions. Details: report/APPENDIX.md A1.</span>

---

# Experiment workflow: pseudocode

```text
for each model, language, protocol, size, seed:
    model = load_model(checkpoint)
    H, F = sample_data(language, protocol, seed)  # data.py
    L = build_matrix(model, H, F, k=50)            # matrix.py
    save(L, settings, selected_tokens)

    spectrum = SVD(L)
    alpha, effective_rank, restricted_KL = analyze(L)  # analysis.py
    save_summary(alpha, effective_rank, restricted_KL)

compare_conditions_and_plot()  # report scripts
```

<span class="small">Conceptual pseudocode. In the implementation, scripts/build_matrix.py → experiments.build → matrix.extended_logit_matrix builds the matrix; analysis and plotting follow after saving.</span>

---

# Result 1: how to read the figure

<div class="figure">

![height:305px](../report/figures/main/fig1_alpha_by_protocol.png)

</div>

<span class="small">**Left:** OLMo-2 1B; **right:** Qwen3-0.6B. Each group on the x-axis is a language; the y-axis is raw α (higher = faster singular-value decay).</span>

<span class="small">**Trained:** ● character window · □ token window · ◆ character window adjusted to match English mean token length. **Gray outline:** untrained step 0, available only for OLMo; there is no untrained token-matched run.</span>

<span class="small">The dashed line marks α = 0.5. Points are horizontally offset to avoid overlap; each is a single $n=2000$ estimate, not an error bar.</span>

---

# Result 1: what changes with length controls?

**Example: OLMo-2 1B, English vs. Telugu**

| Input length protocol | English α | Telugu α | Difference |
| --- | ---: | ---: | ---: |
| Character window ● | 0.527 | 0.676 | 0.149 |
| Token window □ | 0.521 | 0.583 | 0.062 |
| Token-matched characters ◆ | 0.527 | 0.628 | 0.101 |

- Equal token windows **reduce the English–Telugu gap**; token-matched characters retain more of it.
- The measured difference depends on how the input is sampled; this comparison does not isolate a single cause.

<span class="small">$n=2000$, seed 0; English's token-matched value reuses its character-window matrix.</span>

---

# Result 2: matrix size and model size

<div class="figure">

![height:300px](../report/figures/main/fig4_scale_and_model_size.png)

</div>

<span class="small">**Axes:** language vs. raw α (higher = faster decay). **Left:** black = OLMo 1B, gray = Qwen 0.6B; dashed circles = $n=300$, solid squares = $n=2000$. **Right:** one line per trained model, all $n=2000$.</span>

- At $n=2000$, English has the lowest α in all four models; the language range is smaller than at $n=300$.
- The size comparison also changes precision and inputs; model comparisons change checkpoints and training.

---

# Result 3: language differences before training

<div class="figure">

![height:300px](../report/figures/main/fig5_training_baseline.png)

</div>

<span class="small">**Axes:** language vs. raw α. **Left:** character windows; **right:** token windows. Black circles = trained OLMo-2 1B; gray squares = the same architecture at step 0.</span>

- Khmer and Telugu already have higher α than the other four languages at step 0 under both controls.
- The difference is consistent with input or tokenizer effects, but the baseline does not isolate a cause.

---

# Result 4: metrics describe different properties

<div class="figure">

![height:300px](../report/figures/main/fig6_rank_and_kl.png)

</div>

<span class="small">**X-axis:** language; each line is a trained model. **Left:** effective rank / $n$ after subtracting each column's mean across histories; higher means a more spread-out spectrum. **Right:** rank-10 approximation KL; lower means closer predictions over the selected 50 tokens.</span>

- English has the highest centered effective rank in all four models.
- KL is restricted to the 50 candidates, not full-vocabulary loss; the two panels measure different properties.

---

# Result 5: relationship with resource proxies

<div class="figure">

![height:300px](../results/figures/alpha_vs_resource_token-window_n2000.png)

</div>

<span class="small">**X-axis:** Common Crawl share (log scale; a resource proxy). **Y-axis:** raw α on the left, history-centered α on the right. Each labeled point is a language; shape identifies the model. Compare points of the same shape across languages.</span>

- For raw α, Qwen3-8B has ρ = −0.829 (unadjusted p = 0.042); other models differ.
- Six languages and many tests: **no general monotonic relationship is established**. The proxy is not each model's training mixture.

---

# Result 6: comparing parallel content

<div class="figure">

![height:300px](../report/figures/main/fig2_alpha_vs_competence.png)

</div>

<span class="small">**Left:** OLMo-2 1B; **right:** Qwen3-0.6B. Each labeled point is a language. **X:** mean bits to encode a shared question (lower is better); **Y:** PolyMath raw α ($n=250$). Error bars show subsample SD, not confidence intervals.</span>

- Swahili is farthest right in both panels, but does not have the highest α.
- The rank correlations differ between models; encoding cost is a proxy, not answer accuracy.

---

# Result 7: relationship with hidden representations

<div class="figure">

![height:300px](../report/figures/main/fig3_hidden_vs_logit.png)

</div>

<span class="small">**Left:** OLMo-2 1B; **right:** Qwen3-0.6B. Each labeled point is a language. **X:** final-token hidden-state effective rank; **Y:** centered logit-matrix effective rank on the same histories ($n=300$). Higher rank means a more spread-out spectrum.</span>

- Language orderings align more for OLMo (ρ = 0.829) than Qwen (ρ = 0.257).
- Only six languages; reported p-values are unadjusted, so a general relationship is not established.

---

# Takeaways and limitations

- English has the lowest raw α across models at $n=2000$ with token windows
- Length controls and the untrained baseline change how language differences can be interpreted
- **A general lower-resource → lower-rank relationship is not established**
- Most $n=2000$ results are single-seed point estimates; independent seeds and further controls are needed

<span class="small">Full results: [report/REPORT.md](../report/REPORT.md); methods: [report/APPENDIX.md](../report/APPENDIX.md). Figures from that report and results/figures.</span>

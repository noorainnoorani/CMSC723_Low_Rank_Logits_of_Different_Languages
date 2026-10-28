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

# Result 1: length controls change the language gap

<div class="figure">

![height:390px](../report/figures/main/fig1_alpha_by_protocol.png)

</div>

- OLMo 1B's α range: **0.149** with character windows → **0.080** with token windows
- Equal token budgets reduce the gap; differences persist with character-aligned token matching

---

# Result 2: matrix size and model size

<div class="figure">

![height:390px](../report/figures/main/fig4_scale_and_model_size.png)

</div>

- At $n=2000$ with token windows, English has the lowest raw α in all four models
- Gaps shrink compared with $n=300$; model-size comparisons also change training and checkpoints

---

# Result 3: language differences before training

<div class="figure">

![height:390px](../report/figures/main/fig5_training_baseline.png)

</div>

- Khmer and Telugu already have high α at step 0
- Consistent with an input or tokenizer contribution, but **no single cause is isolated**

---

# Result 4: metrics describe different properties

<div class="figure">

![height:370px](../report/figures/main/fig6_rank_and_kl.png)

</div>

- Subtracting each column's mean across histories isolates history-dependent variation
- Rank-10 KL renormalizes over the 50 selected tokens; it is not full-vocabulary loss

---

# Result 5: relationship with resource proxies

<div class="figure">

![height:370px](../results/figures/alpha_vs_resource_token-window_n2000.png)

</div>

- Qwen3-8B has a nominal correlation (ρ = −0.829, unadjusted p = 0.042)
- Six languages and many tests: **no general monotonic relationship is established**
- Common Crawl share is a proxy, not each model's training mixture

---

# Result 6: comparing parallel content

<div class="figure">

![height:370px](../report/figures/main/fig2_alpha_vs_competence.png)

</div>

- On shared PolyMath questions, the language with the highest α varies by model
- Bits needed to encode a question is a competence proxy, not answer accuracy
- Swahili has the highest bits in both models but not the highest α

---

# Result 7: relationship with hidden representations

<div class="figure">

![height:370px](../report/figures/main/fig3_hidden_vs_logit.png)

</div>

- Compare hidden-state and centered-logit effective rank ($n=300$)
- Correlation appears for OLMo but is weaker for Qwen; a general law is not established

---

# Takeaways and limitations

- English has the lowest raw α across models at $n=2000$ with token windows
- Length controls and the untrained baseline change how language differences can be interpreted
- **A general lower-resource → lower-rank relationship is not established**
- Most $n=2000$ results are single-seed point estimates; independent seeds and further controls are needed

<span class="small">Full results: [report/REPORT.md](../report/REPORT.md); methods: [report/APPENDIX.md](../report/APPENDIX.md). Figures from that report and results/figures.</span>

---
marp: true
theme: default
paginate: true
math: mathjax
style: |
  section { font-family: Arial, sans-serif; font-size: 29px; color: #172b45; padding: 40px 56px; }
  h1 { color: #163c70; font-size: 1.4em; }
  h2 { color: #2464a0; }
  strong { color: #a44927; }
  table { font-size: 0.78em; }
  footer { font-size: 12px; }
  .small { font-size: 17.5px; }
  .source { font-size: 10.5px; color: #5f6b76; line-height: 1.15; margin-top: 2px; }
  .figure { text-align: center; }
  section.controls { font-size: 24px; padding: 32px 48px; }
  section.controls h1 { font-size: 1.35em; margin: 0 0 12px; }
  section.controls .figure p { margin: 0; }
  section.controls ul { margin: 12px 0 8px; }
  section.controls li { margin: 0.15em 0; }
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
- In the paper's OLMo-1B experiment, the untrained checkpoint has slower decay; low-rank structure emerges during pretraining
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

| Future | History |
| --- | --- |
| friend's happiness. Cast Sivaji Ganesan as Raja Vanisri as Janaki A. | Lights. It was released on June 11, 2020 on Bandcamp. All proceeds of this |

1. Sample distinct documents and a **200-character window** from each.
2. Split at ℓ = 50–200 characters, rounding to a nearby word boundary.
3. Keep prefixes as histories and suffixes as futures; combine across documents.

<span class="small">Example from our Wikipedia character-window run (English, seed 0). The original paper's main spectrum experiment uses approximately 10,000 of each; empty futures are discarded. Tokens inside documents are not shuffled.</span>

---

# Extended logit matrix: rows, columns and top-k

Each cell is the vocabulary-centered next-token logit:

$$L_{h,(f,z)}=\ell(z\mid h\oplus f),\qquad
\ell(z\mid x)=\log P(z\mid x)-\frac{1}{|V|}\sum_{v\in V}\log P(v\mid x).$$

| **History ↓ / Future + next token →** | **$f_1$, $z_{1,1}$** | **$f_1$, $z_{1,2}$** | **…** | **$f_2$, $z_{2,1}$** | **…** |
| --- | --- | --- | --- | --- | --- |
| **$h_1$** | $\ell(z_{1,1}\mid h_1\oplus f_1)$ | $\ell(z_{1,2}\mid h_1\oplus f_1)$ | … | $\ell(z_{2,1}\mid h_1\oplus f_2)$ | … |
| **$h_2$** | $\ell(z_{1,1}\mid h_2\oplus f_1)$ | $\ell(z_{1,2}\mid h_2\oplus f_1)$ | … | $\ell(z_{2,1}\mid h_2\oplus f_2)$ | … |
| **…** | … | … | … | … | … |

- **One row = one history** $h_i$; **one column = one pair** $(f_j, z_{j,t})$
- For each future $f_j$ alone, select its **top 50 next tokens**; use the same tokens for every history
- A cell scores that token **after the combined input** $h_i\oplus f_j$

---

# How do we measure low-rank structure?

<div class="figure">

![height:300px](figures/presentation/paper-fig2-olmo7b.svg)

</div>

- Singular values decay approximately as $\sigma_i\approx C i^{-\alpha}$; larger α means faster decay
- Original paper: OLMo-7B spectrum, **α ≈ 0.536**; curves compare matrix sizes
- Also compare a rank-$r$ approximation with the original predictions using KL divergence, $\mathrm{KL}(P\,\|\,Q)=\sum_x P(x)\log\frac{P(x)}{Q(x)}$

<span class="small">Figure 2 from [Golowich, Liu & Shetty (2025), §3.1](https://arxiv.org/html/2510.24966v1). α is a fitted descriptive statistic, not itself a dimension count.</span>

---

# Why does α = 0.5 matter?

Suppose the **entire** singular-value spectrum follows $\sigma_i \propto i^{-\alpha}$. The squared error of a rank-$r$ SVD approximation is $\sum_{i>r}\sigma_i^2$.

- **α > 0.5:** the squared singular values have a convergent tail. For any desired relative error, a sufficiently large rank can suffice independently of matrix size.
- **α < 0.5:** under this power-law assumption, a fixed rank cannot retain a fixed fraction of energy as the matrix grows.
- Near 0.5, convergence can be slow: **α > 0.5 does not guarantee that rank 50 or 100 is accurate**.

<span class="small">This is a theoretical result under an assumed power law, not a pass/fail test for a finite fitted α. Our fit includes a tail correction; we also measure approximation error and restricted KL. Source: [Golowich et al., Appendix A.1.4](https://arxiv.org/html/2510.24966v1#A1.SS4).</span>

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

# Why does low-rank structure matter?

Each history corresponds to a row of logits across **many futures and next tokens**.
If basis histories span the target row, its predictions can be approximated as

$$L_{h_*,(f,z)}\;\approx\;\sum_i v_i\,L_{h_i,(f,z)}.$$

- The histories $h_i$ need not be semantically related to the target $h_*$.
- The same weights $v_i$ can be useful for different futures **if the row relationship generalizes**.
- The paper finds empirical evidence of shared structure even for nonsensical futures.

<span class="small">Low rank alone does not guarantee that chosen histories span the target or that weights fitted on finite probe futures generalize. Source: [Golowich et al., §§3.2–3.3](https://arxiv.org/html/2510.24966v1).</span>

---

# LinGen: generating from combined logits

**Calibrate with the target; generate by combining logits from unrelated histories.**

**1. Calibration:** fit weights $v_i$ using probe futures $F$:

$$v^*=\arg\min_v\left\|L(h_*,F)-\sum_i v_i L(h_i,F)\right\|_2^2$$

**2. Generation:** for the generated suffix $g$, combine basis-history logits:

$$\hat{\ell}(\cdot\mid g)=\sum_i v_i^*\ell(\cdot\mid h_i\oplus g),\qquad z\sim\operatorname{softmax}(\hat{\ell}(\cdot\mid g))$$

Append $z$ to $g$ and repeat. $h_*$ is the target; $h_i$ are unrelated basis histories.

<span class="small">The target is queried during calibration, not generation. Source: [Golowich et al., §3.3](https://arxiv.org/html/2510.24966v1).</span>

---

# LinGen: assumptions and open questions

- **Additional conditions:** basis histories must represent the target well, and weights fitted on probe futures must generalize to generated suffixes.
- **Proposed idea:** fit weights using a separate model $M'$; query the target model $M$ on unrelated histories during generation. The paper does not test this transfer.
- The paper suggests a possible way around input filters; **safety bypass remains an open question**, not a demonstrated result.
- **Our partial reproduction** covers the singular-value spectrum and restricted KL; it does not include the paper's LinGen generation experiments.

<span class="small">Sources: [Golowich et al., §§3.2–3.3 and 5](https://arxiv.org/html/2510.24966v1); see also Appendix C.4 for a conditional generalization bound.</span>

---

# Our experiments: question and scope

**Are lower-resource languages closer to low rank?**

| Component | Setting | Results |
| --- | --- | --- |
| Trained models | OLMo-2 1B / 7B, Qwen3-0.6B / 8B Base | 1–7 |
| Untrained | OLMo-2 1B at step 0 | 3 |
| Wikipedia | en, zh, ja, sw, km, te (20231101) | 1–5, 7 |
| PolyMath | en, zh, ja, th, bn, sw, te; shared questions | 6 |
| Scale | 168 matrices, $k=50$; main comparison at $n=2000$ | 1–5 |

<span class="small">Wikipedia languages: English, Chinese, Japanese, Swahili, Khmer, Telugu. Matrix definition and top-k selection follow the original paper.</span>

---

<!-- _class: language-overview -->

<style scoped>
section.language-overview { padding: 28px 48px; }
section.language-overview h1 { margin-bottom: 8px; }
.language-intro { font-size: 19px; margin: 0 0 12px; }
.language-columns { display: grid; grid-template-columns: 1fr 1fr; gap: 22px; }
.language-group { background: #f1f5fa; border-top: 4px solid #2464a0; border-radius: 6px; padding: 12px 18px; }
.language-group h2 { font-size: 24px; line-height: 1.2; margin: 0 0 8px; }
.language-group h3 { font-size: 19px; color: #a44927; margin: 10px 0 6px; }
.language-group h4 { font-size: 15px; color: #2464a0; margin: 7px 0 1px; }
.language-group p { font-size: 18px; line-height: 1.25; margin: 0; }
.language-notes { font-size: 14px; line-height: 1.35; margin-top: 10px; }
</style>

# Languages in this deck: names and codes

<p class="language-intro">25 languages across the main experiments, controls, and PolyMath. Script → resources → region.</p>

<div class="language-columns">
<div class="language-group">
<h2>Latin · 9 languages</h2>
<h3>Higher-resource · 4</h3>
<h4>Europe / global</h4>
<p>English (en), French (fr), German (de), Spanish (es)</p>
<h3>Lower-resource · 5</h3>
<h4>East Africa</h4>
<p>Swahili (sw), Somali (so)</p>
<h4>West Africa</h4>
<p>Hausa (ha), Yoruba (yo)</p>
<h4>Southern Africa</h4>
<p>Zulu (zu)</p>
</div>
<div class="language-group">
<h2>Non-Latin · 16 languages</h2>
<h3>Higher-resource · 6</h3>
<h4>East Asia</h4>
<p>Chinese (zh), Japanese (ja), Korean (ko)</p>
<h4>Europe / Eastern Europe &amp; North Asia</h4>
<p>Greek (el) / Russian (ru)</p>
<h4>West Asia / North Africa</h4>
<p>Arabic (ar)</p>
<h3>Lower-resource · 10</h3>
<h4>South Asia</h4>
<p>Bengali (bn), Telugu (te), Sinhala (si)</p>
<h4>Southeast Asia</h4>
<p>Khmer (km), Thai (th), Lao (lo), Burmese (my)</p>
<h4>South Caucasus</h4>
<p>Georgian (ka), Armenian (hy)</p>
<h4>East Africa</h4>
<p>Amharic (am)</p>
</div>
</div>

<p class="language-notes">Latin / Non-Latin refers to the scripts used in these datasets. Non-Latin includes alphabets such as Greek and Cyrillic. Regions are approximate.<br>Lower-resource here = Common Crawl share &lt; 0.5% (CC-MAIN-2026-39; configs/languages.yaml), used only as a proxy.</p>

---

# Our experiments: configurations

| Configuration | Values |
| --- | --- |
| Model / checkpoint | OLMo-2 and Qwen3; trained or OLMo step 0 |
| Dataset / language | Wikipedia: 6 languages; PolyMath: 7 languages |
| Sampling protocol | Character, token, token-matched, or PolyMath |
| Matrix size | $n=300$ or $2000$ for Wikipedia; $250$ for PolyMath |
| Selected tokens | $k=50$ per future |
| Seed | 0 for main results; 1–2 for OLMo token-window pilot |
| Forward precision | bf16 for every run |

<span class="small">Wikipedia uses a seeded shuffled document stream (buffer 10,000); each document contributes a history or a future. PolyMath histories and futures come from different questions. Details: report/APPENDIX.md A1.</span>

---

# Sampling protocols: splitting a window

<div class="figure">

![height:480px](figures/presentation/sampling-protocols.drawio.svg)

</div>

<span class="small">**Token-matched** = character protocol with per-language ranges matched to English token counts.</span>

---

# Model architecture: OLMo-2 and Qwen3

<div class="figure">

![width:1050px](figures/presentation/model-architecture.drawio.svg)

</div>

<span class="small">Numbers are per model size, in the order in each title; from each `config.json`. Block order: Transformers 5.19 source. Step-0 OLMo-2 1B has the trained 1B's config. Each matrix entry uses the last token's logits, mean-centered. Layout follows [Raschka's LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).</span>

---

<!-- _class: tokenizers -->

<style scoped>
table { font-size: 0.6em; line-height: 1.15; width: 100%; }
th, td { padding: 4px 8px; }
ul { font-size: 0.82em; }
</style>

# Tokenizers: how each script is split

| Language | OLMo-2 tokens/char | OLMo-2 types | OLMo-2 byte fragments | Qwen3 tokens/char | Qwen3 types | Qwen3 byte fragments |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| en | 0.24 | 5,136 | 0% | 0.26 | 5,020 | 0% |
| sw | 0.38 | 3,002 | 0% | 0.39 | 2,867 | 0% |
| ja | 1.06 | 2,136 | 38% | 0.77 | 4,706 | 12% |
| zh | 1.19 | 2,750 | 52% | 0.75 | 8,118 | 6% |
| km | 1.49 | 1,106 | 92% | 1.13 | 1,081 | 58% |
| te | 1.67 | 492 | 97% | 1.44 | 391 | 79% |

- Both are byte-level BPE (OLMo-2: 100,278 entries; Qwen3: 151,669). A script without learned merges falls back to UTF-8 bytes: Khmer and Telugu use 3 bytes per character, and in OLMo-2 over 90% of their tokens are such fragments, drawn from few types.
- Hypothesis: α partly reflects how the script is tokenized. At step 0 only km and te, the near-fully fragmented languages, have high α (Result 3a); zh/ja, partly fragmented, do not. Result 3b tests this with seventeen more languages.

<span class="small">Seed-0 $n=300$ character-window samples, histories and futures (600 texts per language). **Types:** distinct token IDs. **Byte fragments:** share of tokens that are not a whole character on their own (decode to U+FFFD). Source: scripts/measure/tokenizer_stats.py.</span>

---

# PolyMath: sampling parallel questions

- Use the same question IDs and history/future assignment across languages.
- Split each question at the same **relative position** across languages, with a nearby word-boundary adjustment where applicable.
- Take histories and futures from **different questions**: 250 histories and 250 futures per language.
- Combine every history with every future to construct the matrix.

<span class="small">Parallel question IDs control content across languages; history–future pairs are not continuous passages. See [Appendix A1](APPENDIX.md#a1-sampling-and-length-controls).</span>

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

# What do the Wikipedia samples look like?

<!-- _class: sample-inputs -->

<style scoped>
section.sample-inputs { padding: 30px 40px; }
section.sample-inputs h1 { margin-bottom: 12px; }
section.sample-inputs table { font-size: 0.68em; line-height: 1.2; width: 100%; }
section.sample-inputs th, section.sample-inputs td { padding: 6px 7px; }
</style>

| Language | History | Future |
| --- | --- | --- |
| English | Lights. It was released on June 11, 2020 on Bandcamp. All proceeds of this | friend's happiness. Cast Sivaji Ganesan as Raja Vanisri as Janaki A. |
| Chinese | 中型蛇類，最長可達1.6米。身體的底色多為紅褐色，體背上有紅黑交錯的環紋和斑塊，呈現紅黑相間的樣子。 | 。檐下施斗拱。天井内有相传杨慎亲植香椽树两株。今祠已辟为“杨升庵纪念馆”。与升庵祠相连 |
| Japanese | 5月14日にタンパベイ・デビルレイズからメジャーデビュー。2000年は、クリーブランド・インディアンスでプレーした。 2001年にヤクルトスワローズ | 元和9年 (1623年)、幕府の要請で松平忠直配流・謹慎に関わり、一時的に岡藩が忠直の配流場に選ばれた。 慶安4年（1651年）に長男久清に家督を譲るまで39年 |
| Swahili | – 29 Machi 1058) alikuwa Papa kuanzia tarehe 2/3 Agosti 1057 hadi kifo chake. | lazima kufungua mzinga wote na tokeo lake pamoja na mavuno mara nyingi |
| Khmer | ស្គរនេះមានរាងធំល្អណាស់ប្រសិនបើយើងយកទៅប្រគេន វត្តវិញល្អណាស់ រួចបានមគ្គផលទៀត | សារ៉េម៉ា និង ហ៊ីយូម៉ា និងថែមទាំងកោះតូចៗជាង ២,២០០ ទៀតនៅឯឆ្នេរសមុទ្រភាគខាងកើតនៃសមុទ្របាល |
| Telugu | రాష్ట్రం ఆరవ ముఖ్యమంత్రిగా జలగం వెంగళరావు ప్రమాణ స్వీకారం (10 డెసెంబర్ 1973 | వర్షాకాలంలో వేయడం జరుగుతుంది. ఖరీఫ్ పంటల సాగు వేయడం వర్షాకాలం ప్రారంభంతో |

<span class="small">Wikipedia · character windows · OLMo-2 1B · $n=2000$ · seed 0</span>

---

# Our spectra: power-law fit at $n=300$ and $n=2000$

<div class="figure">

![height:500px](../results/figures/sv_en_olmo2-1b_n300_vs_n2000.png)

</div>

$$\log\sigma_{i+1} = c - \alpha\log\frac{i}{n} + \beta\log\frac{n-i}{n},\qquad i=1,\dots,n-1,\ \text{weights } 1/i$$

<!-- <span class="small">OLMo-2 1B · Wikipedia English · 12–48-token windows · $k=50$ · seed 0; bf16. **Points:** $\sigma_i/(n\sqrt{k})$; $\sigma_1\approx12.8$ omitted (also excluded from the fit). **Dashed:** the weighted least-squares fit above; the $\beta$ term absorbs the drop at the tail, and the scaling only shifts $c$.</span>

- The first ~10 singular values nearly coincide; beyond them $n=2000$ decays faster, so **α rises from 0.381 to 0.462**.
- The fitted α depends on $n$, so we compare languages only at equal $n$. -->

---

# Result 1: token windows reduce some language gaps

<div class="figure">

![height:330px](figures/main/fig1_alpha_by_protocol.png)

</div>

- English α is **0.472** (characters) and **0.462** (tokens). The Telugu gap falls from **0.144** to **0.074**.
- The α gap does not shrink for every language; token length alone does not explain all differences.

<span class="small">OLMo-2 1B, Wikipedia, $n=2000$, seed 0. Bars show mean history tokens + mean future tokens; token-window sums are about 48 for every language. English α gap is zero by definition. Protocols sample different text, so this is not an isolated causal effect.</span>

---

# Result 2: matrix size and model size

<div class="figure">

![height:300px](figures/main/fig4_scale_and_model_size.png)

</div>

<span class="small">**Axes:** language vs. raw α (higher = faster decay). **Left:** black = OLMo 1B, gray = Qwen 0.6B; dashed circles = $n=300$, solid squares = $n=2000$. **Right:** one line per trained model, all $n=2000$.</span>

- At $n=2000$, English has the lowest α in all four models; the language range is smaller than at $n=300$.
- The size comparison also changes the sampled inputs; model comparisons change checkpoints and training.

---

# English size scaling: reproduction vs. our data

<div class="figure">

![height:320px](figures/main/fig_english_scaling_comparison_raw.png)

</div>

- **29 nested sizes:** n=10–10,000 histories; raw α; one seed per draw.
- **n=10,000:** reproduction α = **0.526**; Wikipedia α = **0.508**.

<span class="small">Reproduction: OLMo-mix wiki, min(n, 9,929) futures. Our data: English Wikipedia, n futures, 12–48-token windows. Corpus, sampling and prefixes differ; the comparison does not isolate a corpus effect.</span>

---

# Wikipedia size scaling: en, zh, fr

<div class="figure">

![height:320px](figures/main/fig_wikipedia_scaling_by_language.png)

</div>

- **29 nested sizes per language:** n=10–10,000; raw α; one seed.
- **n=10,000:** en **0.508**, zh **0.572**, fr **0.514**; en and fr are close, while zh remains higher.

<span class="small">OLMo-2 1B · Wikipedia · 12–48-token windows · k=50 · bf16. Each language uses one nested draw. Increasing n does not control history diversity or establish asymptotic convergence.</span>

---

# Result 3a: language differences before training

<div class="figure">

![height:430px](figures/main/fig5_training_baseline_token.png)

</div>

<span class="small">OLMo-2 1B, 12–48-token windows, $n=2000$, seed 0. Black = trained, gray = step 0.</span>

- km and te already have high α **before training**; training raises the other four much more.

---

<style scoped>
ul { font-size: 0.8em; }
</style>

# Result 3b: step-0 α is high for scripts split into bytes

<div class="figure">

![height:250px](figures/main/fig5_tokenization.png)

</div>

<span class="small">**Top:** byte fragments. **Bottom:** α, trained (black) vs. step 0 (gray). OLMo-2 1B, 12–48 tokens, $n=300$, bf16. Median of sampling seeds 0–4; bars: min–max.</span>

- Controls added (23 languages total), step 0: scripts **ko 0.173, ar 0.254, el 0.289, ru 0.166**; high-resource Latin **fr 0.183, de 0.168, es 0.205**.
- **Step 0:** eight languages with ≈90–98% byte fragments have α 0.37–0.42; the other fifteen have 0.14–0.29.
- **Trained:** the split disappears: en/fr/de/es/ru 0.38–0.42, all others 0.48–0.57. Sampling seeds change texts; the untrained initialization is fixed.

---

<style scoped>
table { font-size: 0.42em; line-height: 1.05; }
th, td { padding: 2px 8px; }
</style>

# Result 3c: tokenization by language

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

<span class="small">OLMo-2 tokenizer on seed-0 $n=300$ character-window samples (600 texts per language). **Byte fragments:** share of tokens that decode to U+FFFD on their own. **Types:** distinct token IDs. **Effective types:** $2^H$, $H$ = entropy of the token-frequency distribution. **Bold** = the six main languages. α: median over sampling seeds 0–4. Source: results/tables/tokenization.csv.</span>

---

<style scoped>
.ex { font-size: 0.60em; margin: 3px 0; line-height: 1.45; }
.tk { display: inline-block; border: 1px solid #9aa7b8; border-radius: 3px; padding: 0 3px; margin: 1px; background: #fff; }
.fr { background: #f6d2b8; border-color: #c9773f; }
.fr sub { font-size: 0.6em; color: #a44927; }
.gl { color: #5a6b80; font-size: 0.85em; }
ul { font-size: 0.64em; margin-top: 8px; }
</style>

# Result 3d: why ja, zh, and ko stay low at step 0

<div class="ex"><b>en</b> <span class="tk">Tok</span><span class="tk">yo</span><span class="tk">␣is</span><span class="tk">␣the</span><span class="tk">␣capital</span><span class="tk">␣of</span><span class="tk">␣Japan</span><span class="tk">.</span> <span class="gl">30 chars → 8 tokens · English baseline.</span></div>
<div class="ex"><b>zh</b> <span class="tk">北京</span><span class="tk">是</span><span class="tk">中国</span><span class="tk">的</span><span class="tk">首</span><span class="tk">都</span><span class="tk">。</span> <span class="gl">9 chars → 7 tokens · Beijing is the capital of China.</span></div>
<div class="ex"><b>zh</b> <span class="tk">我</span><span class="tk fr">喜<sub>2</sub></span><span class="tk fr">欢<sub>2</sub></span><span class="tk fr">猫<sub>3</sub></span><span class="tk">。</span> <span class="gl">5 chars → 9 tokens · I like cats.</span></div>
<div class="ex"><b>ko</b> <span class="tk">서</span><span class="tk fr">울<sub>2</sub></span><span class="tk">은</span><span class="tk">␣대</span><span class="tk">한</span><span class="tk fr">민<sub>2</sub></span><span class="tk fr">국<sub>2</sub></span><span class="tk">의</span><span class="tk">␣수</span><span class="tk">도</span><span class="tk">다</span><span class="tk">.</span> <span class="gl">14 chars → 15 tokens · Seoul is the capital of South Korea.</span></div>
<div class="ex"><b>ko</b> <span class="tk">나</span><span class="tk">는</span><span class="tk fr">␣고<sub>2</sub></span><span class="tk fr">양<sub>2</sub></span><span class="tk">이</span><span class="tk">를</span><span class="tk fr">␣좋<sub>2</sub></span><span class="tk">아</span><span class="tk">한다</span><span class="tk">.</span> <span class="gl">13 chars → 13 tokens · I like cats.</span></div>
<div class="ex"><b>km</b> <span class="tk fr">ភ<sub>2</sub></span><span class="tk fr">្ន<sub>2</sub></span><span class="tk fr">ំ<sub>2</sub></span><span class="tk fr">ព<sub>2</sub></span><span class="tk fr">េ<sub>2</sub></span><span class="tk fr">ញ<sub>2</sub></span><span class="tk fr">ជ<sub>2</sub></span><span class="tk fr">ារ<sub>2</sub></span><span class="tk fr">ាជ<sub>2</sub></span><span class="tk fr">ធ<sub>2</sub></span><span class="tk fr">ាន<sub>2</sub></span><span class="tk fr">ី<sub>2</sub></span><span class="tk fr">ន<sub>2</sub></span><span class="tk fr">ៃ<sub>2</sub></span><span class="tk fr">ក<sub>2</sub></span><span class="tk fr">ម<sub>2</sub></span><span class="tk fr">្ព<sub>2</sub></span><span class="tk fr">ុ<sub>2</sub></span><span class="tk fr">ជ<sub>2</sub></span><span class="tk">ា</span><span class="tk fr">។<sub>2</sub></span> <span class="gl">26 chars → 41 tokens · Phnom Penh is the capital of Cambodia.</span></div>
<div class="ex"><b>te</b> <span class="tk fr">హ<sub>2</sub></span><span class="tk fr">ై<sub>2</sub></span><span class="tk fr">ద<sub>2</sub></span><span class="tk fr">ర<sub>2</sub></span><span class="tk fr">ా<sub>2</sub></span><span class="tk fr">బ<sub>2</sub></span><span class="tk fr">ా<sub>2</sub></span><span class="tk fr">ద<sub>2</sub></span><span class="tk fr">్<sub>2</sub></span><span class="tk fr">␣త<sub>2</sub></span><span class="tk fr">ె<sub>2</sub></span><span class="tk fr">ల<sub>2</sub></span><span class="tk fr">ం<sub>2</sub></span><span class="tk fr">గ<sub>2</sub></span><span class="tk fr">ా<sub>2</sub></span><span class="tk fr">ణ<sub>2</sub></span><span class="tk fr">␣ర<sub>2</sub></span><span class="tk fr">ా<sub>2</sub></span><span class="tk fr">జ<sub>2</sub></span><span class="tk fr">ధ<sub>2</sub></span><span class="tk fr">ా<sub>2</sub></span><span class="tk fr">న<sub>2</sub></span><span class="tk fr">ి<sub>2</sub></span><span class="tk">.</span> <span class="gl">26 chars → 47 tokens · Hyderabad is the capital of Telangana.</span></div>

- **Whole tokens coexist with byte splits:** zh retains character and word tokens. ko retains 서, 은, 의, 한다 alongside split syllables 울, 민, 국.
- **Fragments remain diverse:** zh has 392 distinct fragment types; ja and ko each have 362, compared with 62–82 in km/te.
- **Token diversity fits the contrast:** ja/zh/ko have 496/578/345 effective types, versus 20–26 in te/km. ko has 51% byte fragments but step-0 α = **0.173**. The mechanism remains a hypothesis.

<span class="small">OLMo-2 tokenizer. White box = one token; orange box = character(s) split into byte-fragment tokens (subscript = number of tokens). Source: scripts/report/tokenization_examples.py.</span>

---

<style scoped>
table { font-size: 0.85em; }
ul { font-size: 0.75em; }
.small { font-size: 16px; line-height: 1.35; }
</style>

# Result 3d: splitting can repeat the same fragment

| Character | UTF-8 bytes | Token IDs |
| --- | --- | --- |
| క | `e0 b0 95` | `[32405, 243]` |
| గ | `e0 b0 97` | `[32405, 245]` |
| త | `e0 b0 a4` | `[32405, 97]` |
| న | `e0 b0 a8` | `[32405, 101]` |

- **Different characters, the same prefix:** token **32405** encodes the shared bytes `e0 b0`.
- In this example, **4 of 8 tokens are identical**. The second token preserves each character's identity.
- ja/zh/ko have 362–392 distinct fragment types in the samples; km/te have 62–82. **Splitting alone does not imply low diversity.**

<span class="small">Actual OLMo-2 encodings of isolated characters; BPE merges can change with context. The 4/8 fraction describes this example, not the full Telugu corpus. Source: scripts/report/tokenization_examples.py.</span>

---

<style scoped>
ul { font-size: 0.78em; }
.small { font-size: 16px; line-height: 1.35; }
</style>

# Result 3d: a common fragment does not prove low rank

A toy mean-pooling encoder gives

$$z_i=\tfrac12(e_{\mathrm{shared}}+e_i),\qquad
z_i-\bar z=\tfrac12(e_i-\bar e).$$

- The common fragment can make raw representations more similar, but **centering leaves the same variation directions**, scaled by 1/2.
- Likewise, $L=\mathbf1 b^\top+\varepsilon Z$ gives $PL=\varepsilon PZ$: rescaling alone changes neither centered rank nor spectral shape.
- **Mechanism to test:** does the actual model lose independent variation directions, rather than merely shrink all variation?

<span class="small">BPE is reversible. Token-frequency concentration is observed; its causal effect on the logit spectrum is a hypothesis. Here P subtracts the mean across histories.</span>

---

<style scoped>
ul { font-size: 0.7em; }
</style>

# Result 3e: token diversity before training

<div class="figure">

![height:325px](figures/main/fig5_token_diversity.png)

</div>

<span class="small">Median of seeds 0–4; OLMo-2 1B, token windows, $n=300$. Black = main six.</span>

- **Step 0** correlates with token diversity, and so does the training gain: byte-split scripts gain 0.07–0.15, the others 0.17–0.39 (ρ = +0.68).
- **yo** starts high (step 0: 0.25; tone-marked letters are split) and gains a typical +0.32; **so** starts low (0.16) and gains the most (+0.39).
---

# Result 4: why look beyond raw α?

Results 1–3 compare languages by **raw α** only. Two concerns:

- **Raw $L$ is almost one component.** $\sigma_1$ holds ~99% of the energy and barely depends on the history; it mainly says which candidates are likely in general.
- **α is a fitted slope.** It summarizes a finite spectrum; it does not say whether a low-rank matrix actually reproduces the predictions.

**Question:** do the language differences remain if we (a) remove the shared component, or (b) measure prediction error directly?

- (a) **Centered effective rank** — spread of the history-dependent spectrum, no fit (4a–4b)
- (b) **Rank-10 restricted KL** — prediction error after compressing to 10 components (4c)

---

# Result 4a: centering removes the history-independent part

$$L^{\mathrm{c}}_{i,(j,t)} = L_{i,(j,t)} - \tfrac{1}{|H|}\textstyle\sum_{i'} L_{i',(j,t)}$$

<div class="figure">

![height:220px](figures/main/fig6a_centering_effect.png)

</div>

- Each column loses its mean over the 2000 histories; only **how the score changes with the history** remains.
- $\sigma_1$: 12.8 → 0.29; the rest barely changes. Effective rank: **379 → 1520** ($0.19n \to 0.76n$).

<span class="small">OLMo-2 1B · English · token window · $n=2000$. **Right:** $p_i=\sigma_i/\sum_j\sigma_j$; effective rank $=\exp(-\sum_i p_i\log p_i)$ ($=n$ if uniform). The last centered singular value (≈0) is not plotted.</span>

---

# Result 4b: centered spectra differ in shape across languages

<div class="figure">

![height:230px](figures/main/fig6b_centered_spectra.png)

</div>

<span class="small">OLMo-2 1B · token window · $n=2000$. **Left:** $n\cdot p_i$ (dotted = uniform). **Right:** $p_i$ / English $p_i$; above 1 = more weight than English.</span>

- Other languages put **1.5–2.4×** English's weight on $i=1$; km, te, sw shift weight from the tail ($i \gtrsim 600$) to $i\approx 10$–$500$.
- More concentrated $p$ → lower entropy → lower effective rank: en **0.76n**, te **0.66n**.

---

# Result 4c: restricted KL measures low-rank prediction error

1. Truncate the SVD of **raw** $L$ (not $L^{\mathrm{c}}$) to rank 10 → $L_{10}$.
2. For each pair (history $i$, future $j$), softmax the 50 candidate scores of $L$ and $L_{10}$ → $P_{ij}$, $Q_{ij}$.
3. KL per pair, then a **plain mean over all $|H||F|$ pairs** (nats); **higher = 10 components lose more**:

$$\mathrm{KL}_{ij}=\sum_{t=1}^{50}P_{ijt}\log\frac{P_{ijt}}{Q_{ijt}},\qquad \overline{\mathrm{KL}}=\frac{1}{|H|\,|F|}\sum_{i,j}\mathrm{KL}_{ij}$$

<div class="figure">

![height:185px](figures/main/fig6c_restricted_kl.png)

</div>

<span class="small">Fixed candidates per future, so not full-vocabulary loss; the SVD minimizes Frobenius error, not KL. Wikipedia · token window · $n=2000$.</span>

---

# Result 4d: takeaways

<div class="figure">

![height:220px](figures/main/fig6_rank_and_kl.png)

</div>

- **Robust:** English has the highest centered effective rank in all four models, consistent with its lowest raw α.
- **Metric-dependent:** KL orders languages differently (Qwen3-0.6B: zh > en; Qwen3-8B: sw, zh highest), so “language X is low-dimensional” needs a stated metric.
- **Not low-rank:** the history-dependent part spans 66–83% of $n$, and rank 10 still loses 0.06–0.30 nats.

---

<style scoped>
section { padding: 32px 48px; }
h1 { margin-bottom: 12px; }
ul { font-size: 0.78em; margin-top: 12px; }
li { margin-top: 6px; }
.small { font-size: 15px; line-height: 1.35; }
</style>

# Result 5: relationship with resource proxies

<div class="figure">

![height:320px](../results/figures/alpha_vs_resource_token-window_n2000.png)

</div>

<p class="small"><b>X:</b> Common Crawl share (log). <b>Left:</b> raw α. <b>Right:</b> history-centered α. Markers: OLMo-2 1B / 7B. Token windows · n=2000 · seed 0.</p>

- Raw α vs. Common Crawl: ρ = −0.54 (1B), −0.66 (7B); unadjusted p = 0.27, 0.16. English is lowest in both.
- Centered α: ρ = −0.03 (1B), −0.49 (7B). With six languages, **no monotonic relationship is established**; Common Crawl is a resource proxy.

---

<style scoped>
section { padding: 32px 48px; }
h1 { margin-bottom: 12px; }
ul { font-size: 0.78em; margin-top: 12px; }
li { margin-top: 6px; }
.small { font-size: 15px; line-height: 1.35; }
</style>

# Result 5: Common Crawl on a linear axis

<div class="figure">

![height:310px](../results/figures/alpha_vs_resource_token-window_n2000_linear.png)

</div>

- Same six languages, checkpoints, and α values as the preceding figure; **both Common Crawl axes are linear and start at zero**.
- The large share of English is more visible; low-share languages cluster near zero. The rank correlations are unchanged.

<span class="small">OLMo-2 1B / 7B · Wikipedia · token windows · $n=2000$ · seed 0. Left: raw α; right: history-centered α. Leader lines connect displaced labels to their exact points.</span>

---

# Result 6: comparing parallel content

<div class="figure">

![height:300px](figures/main/fig2_alpha_vs_competence.png)

</div>

<span class="small">**Left:** OLMo-2 1B; **right:** Qwen3-0.6B. Each labeled point is a language. **X:** mean bits to encode a shared question (lower is better); **Y:** PolyMath raw α ($n=250$). Error bars show subsample SD, not confidence intervals.</span>

- Swahili is farthest right in both panels, but does not have the highest α.
- The rank correlations differ between models; encoding cost is a proxy, not answer accuracy.

---

# Takeaways and limitations

- English has the lowest raw α across models at $n=2000$ with token windows
- Length controls and the untrained baseline change how language differences can be interpreted
- **A general lower-resource → lower-rank relationship is not established**
- Sampling replication covers $n=300$ (1B: 100 seeds; 7B: 10) and OLMo-2 1B token windows at $n=2000$ (20 languages, 10 seeds); other main conditions remain single-seed

<span class="small">Full results: [report/REPORT.md](REPORT.md); methods: [report/APPENDIX.md](APPENDIX.md). Figures from that report and results/figures.</span>


---

# Supplement: 100 sampling seeds per language

<div class="figure">

![width:1180px](figures/supp/S6_token_window_alpha_100seeds.png)

</div>

<span class="small">OLMo-2 1B · Wikipedia · 12–48-token windows · $n=300$, $k=50$, bf16 · seeds 0–99 per language (2,300 matrices, 23 languages). **X:** language, ordered by this reference condition's mean α; the same order is used for the other seed figures. **Y:** raw α. Dots show all seed estimates; boxes show quartiles and medians.</span>

- Median α: en 0.376 < fr, es, de, ru 0.40–0.41 < the other 18 languages 0.475–0.561 (yo highest, then so 0.552).
- English is lowest in 96 of 100 seeds (fr or es in the rest); yo or so is highest in 98.
- Across-seed sample SD: 0.007–0.023 (widest: am, ka); sampling spread, not training uncertainty.

---

# Supplement: extreme seeds remain unexplained

| Language | Seed | Raw α | Language median α |
| --- | ---: | ---: | ---: |
| English | 31 | 0.4170 | 0.3756 |
| Swahili | 52 | 0.5329 | 0.5070 |
| Telugu | 76 | 0.5243 | 0.4933 |

- All seed estimates are retained, including these selected extremes.
- Spectra and sampled inputs have not been inspected here; the cause is unresolved.
- These examples concern $n=300$; a separate OLMo-2 1B $n=2000$ check now covers 20 languages and 10 seeds (supplement below).

<span class="small">Source: [per-seed CSV](../results/seed_variability/token_window_alpha_100seeds.csv). Protocol and summary: final supplement in [REPORT.md](REPORT.md).</span>

---

# Supplement: 10 sampling seeds with OLMo-2 7B

<div class="figure">

![width:1180px](figures/supp/S7_token_window_alpha_7b_10seeds.png)

</div>

<span class="small">OLMo-2 7B · Wikipedia · 12–48-token windows · $n=300$, $k=50$, bf16 · seeds 0–9 per language (230 matrices, 23 languages). **X:** language; **Y:** raw α.</span>

- English is lowest in all 10 seeds (0.350); yo is highest in 9 (0.529), so in 1. Medians follow 1B with Spearman ρ = 0.74 (13 seed-study languages alone: 0.96).
- 7B α is lower than 1B for most languages (−0.026 to −0.069), but not for ha (+0.020), hy, my (≈0), lo, or zh (−0.01); across-seed SD 0.004–0.013.

<span class="small">Source: per-seed CSVs, [13 languages](../results/seed_variability/token_window_alpha_7b_10seeds.csv) and [10 added](../results/seed_variability/token_window_alpha_7b_10seeds_extra.csv).</span>

---

<!-- _class: controls -->

# Supplement: controls and robustness checks

| Check | Model | Languages | Sampling seeds | n |
| --- | --- | ---: | ---: | ---: |
| Reference: 12–48-token windows | OLMo-2 1B | 23 | 100 | 300 |
| Character-window control | OLMo-2 1B | 23 | 10 | 300 |
| Fixed H = F = 48 tokens | OLMo-2 1B | 13 | 300 | 300 |
| Model control: token windows | Qwen3-0.6B-Base | 23 | 10 | 300 |
| Fixed H = F = 48 tokens | Qwen3-0.6B-Base | 23 | 10 | 300 |
| Larger-matrix replication | OLMo-2 1B | 20 | 10 | 2,000 |

- **Comparisons below use seeds 0–9 per condition:** points = medians; bars = observed min–max, not confidence intervals.
- **One language order across seed figures:** increasing mean α in OLMo-2 1B, n=300, 100 token-window seeds. Missing conditions leave blank positions.
- The checkpoint is fixed within each condition. Equal seed labels do **not** mean matched texts across protocols or models.

<span class="small">Wikipedia · k=50 · bf16 · raw α, same spectral fit. Additional checks: k sensitivity, top-k probability coverage, step-0 size scaling and cross-language sampling tests.</span>

---

<!-- _class: controls -->

# Supplement: character-window control

<div class="figure">

![height:310px](figures/supp/S12_character_control.png)

</div>

- **Protocol matters:** median language orderings correlate at ρ = 0.67 across 23 languages.
- Character-minus-token median α ranges from **−0.037 to +0.106**: ja decreases, while am, lo and hy increase substantially.

<span class="small">OLMo-2 1B · n=300 · seeds 0–9 per condition. Character protocol: a 200-character window cut at 50–200 characters; token protocol: a 48-token window cut at 12–48 tokens. Different sampled texts and token lengths; this comparison does not isolate a single cause.</span>

<div class="source">Data: results/seed_variability/char_alpha_10seeds.csv; token_window_alpha_100seeds{,_extra}.csv · Figure: scripts/report/fig_supp_controls.py</div>

---

<!-- _class: controls -->

# Supplement: fixed-length control, OLMo-2 1B

<div class="figure">

![height:310px](figures/supp/S13_fixed48_olmo_control.png)

</div>

- With **48 tokens in each history and future**, α still differs across languages; equal token counts do not remove the language contrast.
- Fixed-minus-window medians: **te +0.162, km +0.089, sw −0.069**. The shift is not uniform across languages.

<span class="small">23 reference language positions; the fixed-length control has results for 13 languages and leaves the other positions blank. n=300 · seeds 0–9 plotted per condition; 300 fixed-length seeds per completed language are available. Fixed H=F=48 uses longer contexts and different texts. Bars show min–max, not confidence intervals.</span>

<div class="source">Data: results/seed_variability/fixed48_alpha_all.csv; token_window_alpha_100seeds{,_extra}.csv · Figure: scripts/report/fig_supp_controls.py</div>

---

<!-- _class: controls -->

# Supplement: model control with Qwen3-0.6B

<div class="figure">

![height:310px](figures/supp/S14_qwen_token_control.png)

</div>

- With the same token-window protocol, language medians correlate at **ρ = 0.78** across the two checkpoints.
- Qwen has a smaller median α range (**0.108 vs. 0.187**) and lower α for 17 of 23 languages; English is lowest in both sets of medians.

<span class="small">23 languages · n=300 · 12–48-token windows · seeds 0–9 per model. Token counts follow the same rule, but tokenizers, sampled texts, parameter counts and training differ. This is a checkpoint comparison, not a controlled model-size intervention.</span>

<div class="source">Data: results/seed_variability/qwen3-0.6b_token_window_alpha_10seeds.csv; token_window_alpha_100seeds{,_extra}.csv · Figure: scripts/report/fig_supp_controls.py</div>

---

<!-- _class: controls -->

# Supplement: fixed-length control, Qwen3-0.6B

<div class="figure">

![height:310px](figures/supp/S14_qwen_fixed48_control.png)

</div>

- Qwen's language ordering changes strongly with the protocol: **ρ = 0.10** between token-window and fixed-length medians.
- Fixed-minus-window median α: **my +0.121, so −0.087**. A language ranking from one protocol does not transfer automatically.

<span class="small">23 languages · n=300 · seeds 0–9 per condition. H=F=48 versus a 48-token window split at 12–48 tokens. Input lengths and sampled texts both change; the differences do not isolate tokenization or training-resource effects. Bars show observed min–max.</span>

<div class="source">Data: results/seed_variability/qwen3-0.6b_{token_window,fixed48}_alpha_10seeds.csv · Figure: scripts/report/fig_supp_controls.py</div>

---

<!-- _class: controls -->

# Supplement: n=2,000 across 10 sampling seeds

<div class="figure">

![height:310px](figures/supp/S15_n2000_seed_control.png)

</div>

- All 20 language medians increase from n=300 to n=2,000 (**+0.003 to +0.085**); language ordering correlates at **ρ = 0.92**.
- The median α range shrinks from **0.187 to 0.111**. English is lowest in all 10 n=2,000 seeds; within-language SD is 0.0016–0.0050.

<span class="small">OLMo-2 1B · 12–48-token windows · seeds 0–9 at each size. All 23 language positions are retained: n=2000 results are unavailable for Amharic (am), Lao (lo) and Zulu (zu), leaving their orange positions blank. Comparisons use the 20 shared languages. Separate samples at each n; bars show text-sampling min–max, not uncertainty across model initializations.</span>

<div class="source">Data: results/seed_variability/token_window_alpha_n2000.csv; token_window_alpha_100seeds{,_extra}.csv · Figure: scripts/report/fig_supp_controls.py</div>

---

<!-- _class: controls -->

# Supplement: sensitivity to the number of columns k

<div class="figure">

![height:320px](figures/supp/S16_k_sensitivity.png)

</div>

- **k=1 differs from larger k.** Over k=5–50, the range of each language's median α is at most 0.036.
- The largest median changes are my (0.036), hy (0.030) and si (0.029); en/fr/de/es/ru each vary by at most 0.008.

<span class="small">OLMo-2 1B · 23 languages × 100 seeds · n=300 · token windows. Eleven k values from 1 to 50. Each curve uses median α across seeds. Columns are subsets of the saved k=50 matrices; no new inference. Changing k also changes matrix width.</span>

<div class="source">Data: results/k_sweep/token_window_n300_alpha_vs_k.csv · Figure: scripts/report/fig_supp_controls.py</div>

---

<!-- _class: controls -->

# Supplement: top-k probability coverage differs by language

<div class="figure">

![height:310px](figures/supp/S17_topk_coverage.png)

</div>

- Mean **top-50 coverage ranges from 58.3% (ha) to 98.4% (te)**; English is 80.8%. Equal k does not mean equal probability coverage.
- This measures candidate selection under the **future-only context**; it does not establish coverage after adding each history, or convert restricted KL into full-vocabulary KL.

<span class="small">OLMo-2 1B · n=300 · 23 languages × 100 seeds; means over futures and seeds. Recomputed top-50 sets exactly match stored sets for 89.3% of futures overall; the mismatches remain undiagnosed. Coverage is a diagnostic, not exact validation of every saved column set.</span>

<div class="source">Data: results/k_sweep/topk_coverage_n300.csv · Method: scripts/k_sweep/topk_coverage.py · Figure: scripts/report/fig_supp_controls.py</div>

---

<!-- _class: controls -->

# Supplement: step-0 control for reproduction size scaling

<div class="figure">

![height:280px](figures/supp/S18_step0_reproduction_scaling.png)

</div>

- On the same reproduction samples, raw α increases with size for **both checkpoints**: step 0, 0.175 → 0.359; trained, 0.412 → 0.526 (n=300 → 10,000).
- The trained-minus-step-0 gap narrows from **0.238 to 0.167**. A size-related rise in α already occurs before training.

<span class="small">OLMo-2 1B · OLMo-mix wiki reproduction · 29 nested sizes · seed 0 · k=50 · bf16. Same histories, futures and prefix; checkpoint-specific top-k. Futures = min(n, 9,929). One initialization and sampled draw; finite-size evidence, not asymptotic convergence.</span>

<div class="source">Data: results/reproduction_scaling/{olmo1b,olmo1b-ckpt0}/alpha_scaling.csv · Figure: scripts/report/fig_supp_controls.py</div>

---

<!-- _class: controls -->

# Supplement: language differences versus sampling variation

| Token windows, n=300 | OLMo-2 1B | OLMo-2 7B |
| --- | ---: | ---: |
| Languages / seeds per language | 23 / 100 | 23 / 10 |
| Median within-language seed SD | 0.011 | 0.008 |
| SD of language means | 0.048 | 0.050 |
| Kruskal–Wallis H | 1,932 | 220 |
| Kruskal–Wallis p | < 10⁻³⁰⁰ | 1.5 × 10⁻³⁴ |
| Welch + Holm significant pairs | 228 / 253 | 212 / 253 |

- Many language differences exceed the observed text-sampling spread at this n; some nearby language pairs remain unresolved.
- Tests condition on these checkpoints, corpora and protocol. Reused articles can reduce independence; seed spread does not measure training or cross-corpus uncertainty.

<span class="small">Two-sided Welch tests; Holm correction over 253 language pairs within each model, family-wise α=0.05. Significance concerns the seed-level fitted α values, not individual matrix entries.</span>

<div class="source">Data: results/tables/language_stats.md; language_pairs_{1b,7b}_n300.csv · Method: scripts/report/language_stats.py</div>

---

# Supplement: final-layer hidden states (formerly Result 7)

<div class="figure">

![height:300px](figures/main/fig3_hidden_vs_logit.png)

</div>

<span class="small">**Left:** OLMo-2 1B; **right:** Qwen3-0.6B. Each labeled point is a language. **X:** final-token hidden-state effective rank; **Y:** centered logit-matrix effective rank on the same histories ($n=300$). Higher rank means a more spread-out spectrum.</span>

- Language orderings align more for OLMo (ρ = 0.83) than Qwen (ρ = 0.03); six languages, unadjusted p-values.
- Moved out of the results: the final-layer state is followed only by the linear unembedding, so its rank largely restates the next-token logits rather than testing an independent representation. Intermediate layers would be the informative comparison.

---

<!-- _class: step0 -->

<style scoped>
section.step0 { font-size: 24px; padding: 28px 48px; }
section.step0 h1 { font-size: 1.35em; margin: 0 0 8px 0; }
section.step0 .figure { margin: 0; }
section.step0 ul { margin: 4px 0 0 0; }
section.step0 li { margin: 0.12em 0; }
</style>

# Result 8: Khmer and Telugu start high before training

<div class="figure">

![height:340px](figures/supp/S8_step0_ceiling.png)

</div>

- **Step-0 gap:** Khmer/Telugu start at α ≈0.46/0.50 (token windows) and 0.51/0.54 (character windows); the other four are 0.25–0.31.
- **Training shift:** token windows pull non-English languages to ≈0.545 while English stays at 0.462; character windows preserve the step-0 order (ρ = 0.83).
- **Question:** what makes km/te different—script, tokenizer, or resource? (next slide)

<span class="small">OLMo-2 1B · Wikipedia · n=2000 · seed 0 · six languages. Lines: step-0 α → trained α. Expanded 23-language n=300 check next.</span>

<div class="source">Data: results/tables/report_table.csv · caches: results/summary_cache/ · matrices: results/matrices/</div>

---

<!-- _class: expanded -->

<style scoped>
section.expanded { font-size: 22px; padding: 24px 44px; }
section.expanded h1 { font-size: 1.35em; margin: 0 0 8px 0; }
section.expanded .figure { margin: 0; }
section.expanded ul { margin: 4px 0 0 0; }
section.expanded li { margin: 0.12em 0; }
</style>

# Result 8 (expanded): the step-0 jump across 23 languages

<div class="figure">

![height:450px](figures/supp/S11_step0_23langs.png)

</div>

- **Step 0:** the 8 byte-split scripts sit at α 0.37–0.42; the other 15 at 0.14–0.29.
- **After training:** most move to 0.48–0.57; the five large European languages stay lower at 0.38–0.42.

<span class="small">OLMo-2 1B · Wikipedia · n=300 · 5 seeds · 23 languages. Open square = step 0; filled circle = trained; * = main grid.</span>

<div class="source">Data: results/tables/tokenization.csv · caches: results/tokenization/ · step-0 seeds: results/matrices/token_window_seeds/ · tokenizer stats: results/measurements/tokenizer_stats*.json · trained seeds: results/seed_variability/token_window_alpha_100seeds.csv</div>

---

<!-- _class: script -->

<style scoped>
section.script { font-size: 20px; padding: 18px 36px; }
section.script h1 { font-size: 1.28em; margin: 0 0 5px 0; }
section.script .figure { margin: 0; }
section.script ul { margin: 2px 0 0 0; }
section.script li { margin: 0.10em 0; }
</style>

# Result 8 (cont.): effective token types explain the step-0 jump

<div class="figure">

![height:450px](figures/supp/S9_step0_script.png)

</div>

- **Byte-split scripts:** 14–26 effective token types, step-0 α 0.37–0.42 (8 languages).
- **Other scripts:** 57–1,401 effective types, α 0.14–0.29 (15 languages). zh/ja/ko have 38–52% fragments but keep 345–578 types.
- **Pattern:** Spearman ρ = −0.77 across 23 languages. Caveat: n=300, one untrained initialization.

<span class="small">OLMo-2 1B · Wikipedia · n=300 · 5 seeds · 23 languages. Effective types = 2^entropy; circles and squares labeled by language code. Cached summaries; exploratory.</span>

<div class="source">Data: results/tables/tokenization.csv · caches: results/tokenization/ · tokenizer stats: results/measurements/tokenizer_stats*.json</div>

---

<!-- _class: result9 -->

<style scoped>
section.result9 { font-size: 20px; padding: 18px 36px; }
section.result9 h1 { font-size: 1.28em; margin: 0 0 5px 0; }
section.result9 .figure { margin: 0; }
section.result9 ul { margin: 2px 0 0 0; }
section.result9 li { margin: 0.10em 0; }
</style>

# Result 9: gain tracks token diversity, not data amount

<div class="figure">

![height:420px](figures/supp/S10_result9_gain.png)

</div>

- **Gain follows token diversity:** Δα vs effective types ρ = +0.68; byte-split scripts gain 0.07–0.15, others 0.17–0.39.
- **No monotonic association detected:** Δα vs Common Crawl share ρ = +0.07 (p = 0.74); so/yo gain much with little data, English little with the most. Trained α does track CC share, but only via five large European languages.
- **Caveat:** Δα does not isolate training from tokenizer or input effects; n=300, 5 text seeds, one untrained initialization.

<span class="small">OLMo-2 1B · Wikipedia · n=300 · 5 seeds · 23 languages. Δα = trained − step-0 median; circles and squares labeled by language code. Cached summaries; exploratory.</span>

<div class="source">Data: results/tables/tokenization.csv · correlations: results/tables/tokenization_correlations.csv · resource proxies: configs/languages.yaml</div>


---

# Training-associated change vs. Common Crawl share

![height:380px](figures/main/fig_training_delta_cc_n300.png)

- OLMo-2 1B, token windows, n=300: difference of trained and step-0 five-seed medians; 23 languages.
- Spearman ρ = +0.07 (p = 0.737); Common Crawl share is a resource proxy.

---

# Training-associated change at n=2000

![height:400px](figures/main/fig_training_delta_cc_n2000.png)

- OLMo-2 1B, six languages, seed 0; checkpoint rows matched by language and protocol.
- Correlations are exploratory; Δα does not isolate input or tokenizer effects.

---

# Resource availability and α: summary

OLMo-2 1B · 23 languages · n=300 · token-window sampling

| Common Crawl language share vs. | Spearman ρ | p-value |
| --- | ---: | ---: |
| Untrained α (step 0) | −0.285 | 0.188 |
| Trained α | −0.618 | 0.00169 |
| Δα (trained − untrained) | +0.074 | 0.737 |

- **Trained α is negatively correlated with resource share.**
- **No evidence of a monotonic association between resource share and Δα.**

<span class="small">Each checkpoint: median over 5 seeds; Δα is the difference of checkpoint medians. Exploratory, unadjusted p-values. Common Crawl share is a resource proxy; association does not establish causation.</span>

<div class="source">Data: results/tables/resource_checkpoints_n300.csv · statistics: results/tables/resource_checkpoints_n300_stats.csv</div>

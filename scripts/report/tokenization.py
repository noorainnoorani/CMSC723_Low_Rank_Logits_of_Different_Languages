"""Step-0 vs. trained alpha against tokenization and resource proxies, for the grid languages plus languages whose
scripts the OLMo-2 tokenizer covers to different degrees (OLMo-2 1B, 12-48-token windows, n=300, bf16).
A language enters once it has both checkpoints.

Inputs
  results/tokenization/matrices/        extra-language runs and step-0 seeds 1-4 (scripts/run_extra_langs.py)
  results/matrices/token_window_seeds/  step-0 seeds for ko/ar/el/ru (1-4) and fr/de/es (0-4) (scripts/seed_variability.py)
  results/summary_cache/                 grid-language step-0 seed 0
  results/seed_variability/token_window_alpha_100seeds.csv   trained seeds for the 13 seed-study languages
  results/measurements/tokenizer_stats{,_extra}.json          tokenizer statistics (scripts/measure/tokenizer_stats.py)
  configs/languages.yaml                 resource proxies
Outputs
  results/tokenization/summary_cache/<tag>.json   SVD summaries, with singular values
  results/tables/tokenization.csv                 one row per language: tokenization, resources, alpha median/min/max
  results/tables/tokenization_correlations.csv    Spearman rho of alpha against each per-language quantity
  results/tables/tokenization.md                  table for the slides and REPORT.md
  report/figures/main/fig5_tokenization.png       fragmentation and alpha by language
  report/figures/main/fig5_token_diversity.png    step-0 alpha vs. effective token types; trained alpha vs. CC share
"""
import json
from itertools import chain

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from lrm.analysis import summarize
from lrm.config import MAIN_FIGS, MEASUREMENTS, RESULTS, ROOT, TABLES
from lrm.runs import load_runs
from lrm.style import INK, MUTED, plt

SEEDS = range(5)
GRID = ["en", "sw", "ja", "zh", "km", "te"]
SCRIPT_CONTROLS = {"ko", "ar", "el", "ru", "fr", "de", "es"}
SCRIPT = dict(en="Latin", sw="Latin", so="Latin", zu="Latin", ha="Latin", yo="Latin (diacritics)", ja="Kana + Kanji",
              zh="Hanzi", ka="Georgian", hy="Armenian", km="Khmer", my="Myanmar", lo="Lao", te="Telugu",
              am="Ge'ez", si="Sinhala", el="Greek", ar="Arabic", ru="Cyrillic", ko="Hangul", fr="Latin",
              de="Latin", es="Latin")
LANGS = yaml.safe_load((ROOT / "configs/languages.yaml").read_text())
DIR = RESULTS / "tokenization"
cache = DIR / "summary_cache"; cache.mkdir(parents=True, exist_ok=True)

rows = []
script_runs = ((meta, npy) for meta, npy in load_runs(RESULTS / "matrices" / "token_window_seeds")
               if meta["lang"] in SCRIPT_CONTROLS and meta["model"] == "olmo2-1b@stage1-step0-tokens0B"
               and meta.get("units") == "tokens" and meta["n_hist"] == 300
               and meta["n_fut"] == 300 and meta["k"] == 50 and meta.get("dtype") == "bfloat16"
               and meta["l_min"] == 12 and meta["l_max"] == 48 and meta["seed"] in SEEDS)
for meta, npy in chain(load_runs(DIR / "matrices"), script_runs):
    c = cache / f"{meta['tag'].replace('@', '-')}.json"
    if c.exists() and c.stat().st_mtime > npy.stat().st_mtime:
        summ = json.loads(c.read_text())
    else:
        summ = summarize(np.load(npy), meta["n_fut"], meta["k"])
        c.write_text(json.dumps(summ))
    rows.append(dict(lang=meta["lang"], seed=meta["seed"], ckpt="step 0" if meta["revision"] else "trained",
                     alpha=summ["alpha"]))
for lang in GRID:
    summ = json.loads((RESULTS / "summary_cache" /
                       f"wikipedia_olmo2-1b-stage1-step0-tokens0B_{lang}_tokens12-48_H300_F300_k50_s0_bfloat16.json").read_text())
    rows.append(dict(lang=lang, seed=0, ckpt="step 0", alpha=summ["alpha"]))
seeds = pd.read_csv(RESULTS / "seed_variability" / "token_window_alpha_100seeds.csv")
seeds = seeds.assign(ckpt="trained")[["lang", "seed", "ckpt", "alpha"]]
runs = pd.concat([pd.DataFrame(rows), seeds], ignore_index=True)
runs = runs[runs.seed.isin(SEEDS)].drop_duplicates(["lang", "seed", "ckpt"])

stats = [r for f in ["tokenizer_stats.json", "tokenizer_stats_extra.json"]
         for r in json.loads((MEASUREMENTS / f).read_text()) if r["model"] == "olmo2-1b"]
tok = pd.DataFrame(stats).drop_duplicates("lang").set_index("lang")
table = runs.groupby(["lang", "ckpt"]).alpha.agg(["median", "min", "max", "count"]).unstack("ckpt")
table.columns = [f"{ck.replace(' ', '')}_{stat}" for stat, ck in table.columns]
table = tok[["tokens_per_char", "bytes_per_token", "token_types", "byte_fragment_share", "token_entropy_bits",
             "effective_token_types", "gzip_ratio"]].join(table.dropna(), how="inner")
table = table[(table.step0_count == len(SEEDS)) & (table.trained_count == len(SEEDS))]  # complete languages only
table["gain_median"] = table.trained_median - table.step0_median
table["cc_share_pct"] = [LANGS[l]["cc_share_pct"] for l in table.index]
table["wiki_articles"] = [LANGS[l]["wiki_articles"] for l in table.index]
table.insert(0, "script", [SCRIPT[l] for l in table.index])
table.insert(1, "in_grid", table.index.isin(GRID))
table = table.sort_values("byte_fragment_share")
table.to_csv(TABLES / "tokenization.csv", index_label="lang")
print(table.round(3).to_string())

LOG = {"effective_token_types", "cc_share_pct", "wiki_articles"}  # log scale; Spearman is unaffected
corr = []
for y in ["step0_median", "trained_median", "gain_median"]:
    for x in ["byte_fragment_share", "effective_token_types", "tokens_per_char", "gzip_ratio", "cc_share_pct", "wiki_articles"]:
        for subset, d in [("all", table), ("without en", table.drop("en"))]:
            rho, p = spearmanr(d[x], d[y])
            corr.append(dict(alpha=y, quantity=x, languages=subset, n=len(d), spearman=rho, p=p))
corr = pd.DataFrame(corr)
corr.to_csv(TABLES / "tokenization_correlations.csv", index=False)
print(corr[corr.languages == "all"].round(3).to_string(index=False))

fig, (top, ax) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[1, 2.6]))
x = np.arange(len(table))
top.bar(x, 100 * table.byte_fragment_share, color=MUTED, width=0.6)
top.set_ylabel("byte fragments (%)"); top.set_ylim(0, 100)
counts = table.filter(like="_count").to_numpy().astype(int)
per = f"{counts.min()}" if counts.min() == counts.max() else f"{counts.min()}–{counts.max()}"
top.set_title(f"OLMo-2 1B, 12–48-token windows, n=300: median of {per} sampling seeds (bars: min–max)", fontsize=10)
for ck, marker, color, dx in [("trained", "o", INK, 0.12), ("step0", "s", MUTED, -0.12)]:
    med = table[f"{ck}_median"]
    err = [med - table[f"{ck}_min"], table[f"{ck}_max"] - med]
    ax.errorbar(x + dx, med, yerr=err, fmt=marker, color=color, capsize=2, lw=1.2,
                label="step 0" if ck == "step0" else "trained")
ax.set_ylabel("power-law exponent α"); ax.legend(frameon=False, loc="lower right")
ax.set_xticks(x, [f"{l}\n{'(main)' if g else ''}" for l, g in zip(table.index, table.in_grid)])
fig.tight_layout()
MAIN_FIGS.mkdir(parents=True, exist_ok=True)
fig.savefig(MAIN_FIGS / "fig5_tokenization.png", dpi=150)

# Markdown table for the slides and REPORT.md (results/tables/tokenization.md).
md = ["| Language | Script | Byte fragments | Types | Effective types | α step 0 | α trained |",
      "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
for lang, r in table.iterrows():
    name = f"**{lang}**" if r.in_grid else lang
    md.append(f"| {name} | {r.script} | {100 * r.byte_fragment_share:.0f}% | {r.token_types:,} | {r.effective_token_types:,.0f} "
              f"| {r.step0_median:.2f} | {r.trained_median:.2f} |")
(TABLES / "tokenization.md").write_text("\n".join(md) + "\n")

# Step-0 alpha against effective token types; trained alpha against Common Crawl share.
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, x, y, xlabel, ylabel in [
        (axes[0], "effective_token_types", "step0_median", "effective token types (2^entropy, log)", "α at step 0"),
        (axes[1], "cc_share_pct", "trained_median", "Common Crawl share, % (log)", "α trained")]:
    ax.scatter(table[x], table[y], color=[INK if g else MUTED for g in table.in_grid], s=22, zorder=3)
    for lang, r in table.iterrows():
        ax.annotate(lang, (r[x], r[y]), xytext=(4, 2), textcoords="offset points", fontsize=8)
    c = corr[(corr.alpha == y) & (corr.quantity == x) & (corr.languages == "all")].iloc[0]
    ax.set_xscale("log"); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    pv = "p < 0.001" if c.p < 0.001 else f"p = {c.p:.3f}"
    ax.set_title(f"Spearman ρ = {c.spearman:+.2f} ({pv}, {c.n} languages)", fontsize=10)
fig.tight_layout()
fig.savefig(MAIN_FIGS / "fig5_token_diversity.png", dpi=150)

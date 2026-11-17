"""Step-0 vs. trained alpha against byte fragmentation, for the six grid languages plus ten languages whose
scripts the OLMo-2 tokenizer covers to different degrees (OLMo-2 1B, 12-48-token windows, n=300, bf16).

Inputs
  results/tokenization/matrices/        extra-language runs and step-0 seeds 1-4 (scripts/run_extra_langs.py)
  results/summary_cache/                 grid-language step-0 seed 0
  results/seed_variability/token_window_alpha_100seeds.csv   grid-language trained seeds
  results/measurements/tokenizer_stats{,_extra}.json          byte-fragment shares (scripts/measure/tokenizer_stats.py)
Outputs
  results/tokenization/summary_cache/<tag>.json   SVD summaries, with singular values
  results/tables/tokenization.csv                 one row per language: fragmentation, alpha median/min/max per checkpoint
  report/figures/main/fig5_tokenization.png
"""
import json

import numpy as np
import pandas as pd

from lrm.analysis import summarize
from lrm.config import MAIN_FIGS, MEASUREMENTS, RESULTS, TABLES
from lrm.runs import load_runs
from lrm.style import INK, MUTED, plt

SEEDS = range(5)
GRID = ["en", "sw", "ja", "zh", "km", "te"]
SCRIPT = dict(en="Latin", sw="Latin", so="Latin", zu="Latin", ha="Latin", yo="Latin (diacritics)", ja="Kana + Kanji",
              zh="Hanzi", ka="Georgian", hy="Armenian", km="Khmer", my="Myanmar", lo="Lao", te="Telugu",
              am="Ge'ez", si="Sinhala")
DIR = RESULTS / "tokenization"
cache = DIR / "summary_cache"; cache.mkdir(parents=True, exist_ok=True)

rows = []
for meta, npy in load_runs(DIR / "matrices"):
    c = cache / f"{meta['tag']}.json"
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
seeds = seeds[seeds.lang.isin(GRID)].assign(ckpt="trained")[["lang", "seed", "ckpt", "alpha"]]
runs = pd.concat([pd.DataFrame(rows), seeds], ignore_index=True)
runs = runs[runs.seed.isin(SEEDS)]

stats = [r for f in ["tokenizer_stats.json", "tokenizer_stats_extra.json"]
         for r in json.loads((MEASUREMENTS / f).read_text()) if r["model"] == "olmo2-1b"]
tok = pd.DataFrame(stats).drop_duplicates("lang").set_index("lang")
table = runs.groupby(["lang", "ckpt"]).alpha.agg(["median", "min", "max", "count"]).unstack("ckpt")
table.columns = [f"{ck.replace(' ', '')}_{stat}" for stat, ck in table.columns]
table = tok[["tokens_per_char", "bytes_per_token", "token_types", "byte_fragment_share"]].join(table, how="inner")
table.insert(0, "script", [SCRIPT[l] for l in table.index])
table.insert(1, "in_grid", table.index.isin(GRID))
table = table.sort_values("byte_fragment_share")
table.to_csv(TABLES / "tokenization.csv", index_label="lang")
print(table.round(3).to_string())

fig, (top, ax) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[1, 2.6]))
x = np.arange(len(table))
top.bar(x, 100 * table.byte_fragment_share, color=MUTED, width=0.6)
top.set_ylabel("byte fragments (%)"); top.set_ylim(0, 100)
counts = table.filter(like="_count").to_numpy()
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
md = ["| Language | Script | Tokens/char | Types | Byte fragments | α step 0 | α trained |",
      "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
for lang, r in table.iterrows():
    name = f"**{lang}**" if r.in_grid else lang
    md.append(f"| {name} | {r.script} | {r.tokens_per_char:.2f} | {r.token_types:,} | {100 * r.byte_fragment_share:.0f}% "
              f"| {r.step0_median:.2f} | {r.trained_median:.2f} |")
(TABLES / "tokenization.md").write_text("\n".join(md) + "\n")

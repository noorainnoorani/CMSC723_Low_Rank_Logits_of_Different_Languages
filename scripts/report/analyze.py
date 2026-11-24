"""Summarize all saved matrices: power-law exponents, effective ranks, low-rank KL; write CSV + figures."""
import argparse, json, re
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from scipy import stats
from lrm.arrays import array_exists, load_array
from lrm.analysis import summarize
from lrm.config import EXPLORE_FIGS, MATRIX_DIR, ROOT, TABLES
from lrm.runs import load_runs
from lrm.style import COLORS, MUTED, ordered, plt

ap = argparse.ArgumentParser()
ap.add_argument("--matrices", default=str(MATRIX_DIR))
ap.add_argument("--out", default=str(TABLES))
ap.add_argument("--figs", default=str(EXPLORE_FIGS))
ap.add_argument("--fixed-seeds", type=int, default=1,
                help="include fixed-token seed-variability runs with seed below this (0 = none)")
args = ap.parse_args()

LANGS = yaml.safe_load((ROOT / "configs/languages.yaml").read_text())


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


cache = Path(args.matrices).parent / "summary_cache"; cache.mkdir(parents=True, exist_ok=True)
rows, spectra, errors = [], {}, {}
for meta, npy in load_runs(args.matrices, fixed_seeds=args.fixed_seeds):
    if meta.get("dtype", "float32") == "float32" and array_exists(npy.with_name(f"{meta['tag']}_bfloat16.npy")):
        continue  # every run is bf16; skip a leftover fp32 run of the same condition
    c = cache / f"{meta['tag']}.json"
    if c.exists() and c.stat().st_mtime > npy.stat().st_mtime:
        summ = json.loads(c.read_text())
    else:
        summ = summarize(load_array(npy), meta["n_fut"], meta["k"])
        c.write_text(json.dumps(summ))
    key = (meta["protocol"], meta["model"], meta["n_hist"], meta["lang"], meta["seed"])
    spectra[key] = (np.array(summ["sv"]), np.array(summ["sv_centered"]))
    errors[key] = summ["errors"]
    lang = meta["lang"]
    resource = LANGS.get(lang, {})  # languages without resource proxies get NaN and drop out of the correlations
    rows.append(dict(
        protocol=meta["protocol"], model=meta["model"], lang=lang, n=meta["n_hist"], k=meta["k"], seed=meta["seed"],
        alpha=summ["alpha"], alpha_centered=summ["alpha_centered"],
        alpha_down2=summ["downsized"]["2"]["alpha"], alpha_down4=summ["downsized"]["4"]["alpha"],
        eff_rank=summ["eff_rank"], eff_rank_centered=summ["eff_rank_centered"],
        rank90_centered=summ["rank90_centered"], rank99_centered=summ["rank99_centered"],
        sigma1_share=summ["sigma1_share"],
        **{f"kl_r{e['rank']}": e["kl"] for e in summ["errors"]},
        hist_tokens=np.mean(meta["hist_tokens"]), fut_tokens=np.mean(meta["fut_tokens"]),
        cc_share_pct=resource.get("cc_share_pct", np.nan), wiki_articles=resource.get("wiki_articles", np.nan),
    ))
df = pd.DataFrame(rows)
df.to_csv(Path(args.out) / "summary.csv", index=False)
pd.set_option("display.width", 200)
print(df[["protocol", "model", "lang", "seed", "alpha", "alpha_centered", "alpha_down4", "eff_rank_centered",
          "rank90_centered", "kl_r10", "kl_r50", "hist_tokens"]].round(3).to_string(index=False))

# Per-(protocol, model, n) analyses use seed 0 only, so every language contributes one matrix.
df0 = df[df.seed == 0]

# Correlation of exponent with resource level: OLMo only, since Qwen3's training-data language mix is not public.
resource_df = df0[df0.model.str.startswith("olmo2")].dropna(subset=["cc_share_pct"])
corr = []
for (proto, model, n), g in resource_df.groupby(["protocol", "model", "n"]):
    if len(g) >= 4:
        for metric in ["alpha", "alpha_centered", "eff_rank_centered", "kl_r10"]:
            rho, p = stats.spearmanr(np.log(g.cc_share_pct), g[metric])
            corr.append(dict(protocol=proto, model=model, n=n, metric=metric, n_lang=len(g), spearman_vs_log_cc=rho, p=p))
if corr:
    cdf = pd.DataFrame(corr); cdf.to_csv(Path(args.out) / "correlations.csv", index=False)
    print(cdf.round(3).to_string(index=False))

Path(args.figs).mkdir(parents=True, exist_ok=True)

# Spectra per (protocol, model, n)
for (proto, model, n), g in df0.groupby(["protocol", "model", "n"]):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for centered, ax in zip([0, 1], axes):
        for lang in ordered(g.lang):
            r = g[g.lang == lang].iloc[0]
            s = spectra[(proto, model, n, lang, 0)][centered]
            a = r.alpha_centered if centered else r.alpha
            ax.loglog(np.arange(1, len(s) + 1), s, color=COLORS[lang], label=f"{lang} (α={a:.2f})")
        ax.set_xlabel("index i"); ax.set_ylabel("σᵢ / √#entries")
        ax.set_title(("column-centered" if centered else "raw") + " extended logit matrix", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"Singular value decay — {model}, {proto}, n={n}", fontsize=11)
    fig.tight_layout(); fig.savefig(Path(args.figs) / f"spectra_{slug(proto)}_{slug(model)}_n{n}.png", dpi=150); plt.close(fig)

# Average KL vs rank
for (proto, model, n), g in df0.groupby(["protocol", "model", "n"]):
    fig, ax = plt.subplots(figsize=(5, 4))
    for lang in ordered(g.lang):
        e = errors[(proto, model, n, lang, 0)]
        ax.loglog([x["rank"] for x in e], [x["kl"] for x in e], "o-", ms=4, color=COLORS[lang], label=lang)
    ax.set_xlabel("rank r"); ax.set_ylabel("avg KL to best rank-r approx.")
    ax.set_title(f"{model}, {proto}, n={n}", fontsize=10); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(Path(args.figs) / f"kl_{slug(proto)}_{slug(model)}_n{n}.png", dpi=150); plt.close(fig)

# Exponent vs resource level
for (proto, n), g in resource_df.groupby(["protocol", "n"]):
    models = sorted(set(g.model))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    for metric, ax in zip(["alpha", "alpha_centered"], axes):
        for mi, model in enumerate(models):
            gm = g[g.model == model]
            ax.plot(gm.cc_share_pct, gm[metric], ["o", "s", "^", "D"][mi % 4], ms=8, color=MUTED,
                    mfc="white" if mi else MUTED, label=model, linestyle="none")
            for _, r in gm.iterrows():
                ax.annotate(r.lang, (r.cc_share_pct, r[metric]), textcoords="offset points", xytext=(5, 3),
                            fontsize=8, color=COLORS[r.lang])
        ax.set_xscale("log"); ax.set_xlabel("Common Crawl share (%)"); ax.set_ylabel(metric)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"Power-law exponent vs. language resource level ({proto}, n={n})", fontsize=11)
    fig.tight_layout(); fig.savefig(Path(args.figs) / f"alpha_vs_resource_{slug(proto)}_n{n}.png", dpi=150); plt.close(fig)

"""Draw supplementary controls from saved CSVs; no inference or spectral refits.

Run from the repository root: .venv/bin/python scripts/report/fig_supp_controls.py
Protocol/model/size comparisons use seeds 0–9 separately in each condition.
Equal seed labels do not imply matched texts. Bars show observed min–max, not CIs.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from lrm.style import COLORS

ROOT = Path(__file__).resolve().parents[2]
SEEDS = ROOT / "results/seed_variability"
OUT = ROOT / "report/figures/supp"
BLUE, ORANGE, GREY = "#2464a0", "#b65b32", "#777777"

plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e5e0", "axes.axisbelow": True})


def seeds(*names, languages, count):
    data = pd.concat([pd.read_csv(SEEDS / f"{n}.csv") for n in names], ignore_index=True)
    assert data.lang.nunique() == languages
    assert not data.duplicated(["lang", "seed"]).any()
    assert data.groupby("lang").seed.apply(lambda s: set(s) == set(range(count))).all()
    assert np.isfinite(data.alpha).all()
    return data[data.seed < 10].copy()


def stats(data):
    return data.groupby("lang").alpha.agg(["median", "min", "max"])


def reference_order():
    reference = pd.concat([pd.read_csv(SEEDS / f"token_window_alpha_100seeds{s}.csv")
                           for s in ("", "_extra")])
    return reference.groupby("lang").alpha.mean().sort_values().index.tolist()


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=180, facecolor="white")
    plt.close(fig)
    print(OUT.relative_to(ROOT) / f"{name}.png")


def comparison(left, right, labels, name, langs=None):
    a, b = stats(left), stats(right)
    if langs is None:
        langs = reference_order()
    common = [lang for lang in langs if lang in a.index and lang in b.index]
    fig, ax = plt.subplots(figsize=(12, 3.4), layout="constrained")
    x = np.arange(len(langs))
    for table, offset, label, color, marker in [
        (a, -.13, labels[0], BLUE, "o"), (b, .13, labels[1], ORANGE, "s")
    ]:
        t = table.reindex(langs)
        present = t["median"].notna().to_numpy()
        t = t[present]
        ax.errorbar(x[present] + offset, t["median"],
                    yerr=np.stack([t["median"] - t["min"], t["max"] - t["median"]]),
                    fmt=marker, color=color, markersize=5, elinewidth=1.1,
                    capsize=2, label=label, linestyle="none")
    ax.axhline(.5, color=GREY, ls=":", lw=1)
    ax.set(xticks=x, xticklabels=langs, xlabel="Language", ylabel="Raw α")
    ax.set_xlim(-.65, len(langs) - .35)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.22), ncols=2, frameon=False)
    ax.margins(y=.12)
    note = "Order: mean α in OLMo-2 1B, n=300, 100 token-window seeds."
    for label, table in [(labels[0], a), (labels[1], b)]:
        missing = [lang for lang in langs if lang not in table.index]
        if missing:
            note += f" Blank {label}: {', '.join(missing)}."
    fig.supxlabel(note, fontsize=9)
    save(fig, name)
    rho = spearmanr(a.loc[common, "median"], b.loc[common, "median"]).statistic
    delta = b.loc[common, "median"] - a.loc[common, "median"]
    print(f"  {labels}: {len(common)} shared languages; median-order rho={rho:.3f}; "
          f"median differences {delta.min():+.4f} to {delta.max():+.4f}")


def k_sensitivity():
    data = pd.read_csv(ROOT / "results/k_sweep/token_window_n300_alpha_vs_k.csv")
    assert len(data) == 23 * 100 * 11 and not data.duplicated(["lang", "seed", "k"]).any()
    med = data.groupby(["lang", "k"]).alpha.median().unstack()
    assert set(med.columns) == {1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50}
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5), layout="constrained", sharey=True)
    # Two panels keep every language visible without a 23-item legend.
    groups = [["en", "fr", "es", "de", "ru", "sw", "ha", "so", "yo", "zu", "ar", "el"],
              ["ja", "zh", "ko", "hy", "ka", "km", "lo", "my", "te", "si", "am"]]
    for ax, langs, title in zip(axes, groups, ["Latin, Arabic and Greek scripts", "Other scripts"]):
        for lang in langs:
            ax.plot(med.columns, med.loc[lang], marker="o", markersize=2.5,
                    lw=1.4, color=COLORS[lang], label=lang)
        ax.set(xscale="log", xlabel="k retained tokens per future (log)", title=title)
        ax.set_xticks([1, 2, 5, 10, 20, 50], labels=[1, 2, 5, 10, 20, 50])
        ax.axhline(.5, color=GREY, ls=":", lw=.8)
        ax.legend(ncols=4, fontsize=9, loc="lower right", framealpha=.9)
    axes[0].set_ylabel("Median raw α across 100 seeds")
    save(fig, "S16_k_sensitivity")
    spread = med.loc[:, med.columns >= 5].max(axis=1) - med.loc[:, med.columns >= 5].min(axis=1)
    print("  k=5–50 median range:", spread.sort_values().round(4).to_dict())


def coverage():
    data = pd.read_csv(ROOT / "results/k_sweep/topk_coverage_n300.csv")
    assert len(data) == 23 * 100 and not data.duplicated(["lang", "seed"]).any()
    mean = data.groupby("lang").mean(numeric_only=True).reindex(reference_order())
    fig, ax = plt.subplots(figsize=(12, 3.4), layout="constrained")
    x = np.arange(len(mean))
    for key, label, color, marker in [("cov10", "Top 10", GREY, "^"),
                                       ("cov50", "Top 50", BLUE, "o"),
                                       ("cov1000", "Top 1,000", ORANGE, "s")]:
        ax.plot(x, 100 * mean[key], marker=marker, markersize=5, lw=1, label=label, color=color)
    ax.set(xticks=x, xticklabels=mean.index, xlabel="Language (reference α order)",
           ylabel="Mean probability covered (%)", ylim=(30, 102))
    ax.legend(loc="lower right", ncols=3, framealpha=.9)
    save(fig, "S17_topk_coverage")
    print("  exact stored top-50 set match:", data.top50_same_set.mean())


def training_scaling():
    fig, ax = plt.subplots(figsize=(12, 3.5), layout="constrained")
    for model, label, color, marker in [("olmo1b", "Trained", BLUE, "o"),
                                        ("olmo1b-ckpt0", "Step 0", ORANGE, "s")]:
        d = pd.read_csv(ROOT / f"results/reproduction_scaling/{model}/alpha_scaling.csv")
        assert len(d) == 29 and d.n_hist.max() == 10000
        ax.plot(d.n_hist, d.alpha, marker=marker, markersize=4, color=color, label=label)
        ax.annotate(f"{d.alpha.iloc[-1]:.3f}", (d.n_hist.iloc[-1], d.alpha.iloc[-1]),
                    xytext=(7, 0), textcoords="offset points", color=color, va="center")
    ax.axhline(.5, color=GREY, ls=":", lw=1, label="α = 0.5")
    ax.set(xscale="log", xlabel="n histories (log scale)", ylabel="Raw α", xlim=(9, 16000))
    ax.legend(loc="upper left", frameon=False)
    save(fig, "S18_step0_reproduction_scaling")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    token = seeds("token_window_alpha_100seeds", "token_window_alpha_100seeds_extra",
                  languages=23, count=100)
    char = seeds("char_alpha_10seeds", languages=23, count=10)
    fixed = seeds("fixed48_alpha_all", languages=13, count=300)
    qtoken = seeds("qwen3-0.6b_token_window_alpha_10seeds", languages=23, count=10)
    qfixed = seeds("qwen3-0.6b_fixed48_alpha_10seeds", languages=23, count=10)
    large = seeds("token_window_alpha_n2000", languages=20, count=10)
    comparison(token, char, ("12–48-token window", "50–200-character window"), "S12_character_control")
    comparison(token, fixed, ("12–48-token window", "H = F = 48 tokens"), "S13_fixed48_olmo_control")
    comparison(token, qtoken, ("OLMo-2 1B", "Qwen3-0.6B-Base"), "S14_qwen_token_control")
    comparison(qtoken, qfixed, ("12–48-token window", "H = F = 48 tokens"), "S14_qwen_fixed48_control")
    comparison(token, large, ("n = 300", "n = 2,000"), "S15_n2000_seed_control")
    k_sensitivity()
    coverage()
    training_scaling()


if __name__ == "__main__":
    main()

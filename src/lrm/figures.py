"""Main report figures, drawn from results/tables/report_table.csv and results/measurements/.
They need no raw matrices, so they can be redrawn anywhere the repository is checked out."""
import json

import pandas as pd
from scipy import stats

from .config import MEASUREMENTS, TABLES
from .style import COLORS, INK, MUTED, plt

MODELS = ["olmo2-1b", "qwen3-0.6b"]
WIKI_LANGS = ["en", "zh", "ja", "sw", "km", "te"]
PROTOCOLS = ["char (paper)", "token window", "char, token-matched", "char (paper) · untrained", "token window · untrained"]


def load_table():
    return pd.read_csv(TABLES / "report_table.csv")


def load_measurement(name):
    return pd.DataFrame(json.loads((MEASUREMENTS / f"{name}.json").read_text()))


def alpha_by_protocol(table):
    """α per language under each length protocol (Wikipedia, seed 0); error bars = subsample SD."""
    markers = dict(zip(PROTOCOLS, ["o", "s", "D", "o", "s"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, model in zip(axes, MODELS):
        d = table[(table.model == model) & (table.seed == 0) & table.protocol.isin(PROTOCOLS)]
        langs = [l for l in WIKI_LANGS if l in set(d.lang)]
        present = [p for p in PROTOCOLS if p in set(d.protocol)]
        w = 0.8 / max(1, len(present))
        for j, p in enumerate(present):
            dp = d[d.protocol == p].set_index("lang")
            xs = [i - 0.4 + w * (j + 0.5) for i, l in enumerate(langs) if l in dp.index]
            ls = [l for l in langs if l in dp.index]
            untrained = "untrained" in p
            color = MUTED if untrained else INK
            ax.errorbar(xs, dp.loc[ls, "alpha"], yerr=dp.loc[ls, "alpha_sub_sd"], fmt=markers[p], ms=7, color=color,
                        mfc="white" if (untrained or j % 2) else color, capsize=2, lw=1, label=p)
        ax.set_xticks(range(len(langs)), langs)
        ax.axhline(0.5, color=MUTED, lw=1, ls="--")
        ax.set_title(model, fontsize=10)
        ax.set_ylabel("power-law exponent α")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Singular-value decay exponent by language and length protocol (Wikipedia, n = 300, k = 50)", fontsize=11)
    fig.tight_layout()
    return fig


def alpha_vs_competence(table, bits):
    """α of the PolyMath matrices vs. bits needed to encode the same parallel question."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, model in zip(axes, MODELS):
        d = table[(table.model == model) & (table.protocol == "PolyMath (parallel)")].merge(
            bits[bits.model == model], on="lang")
        for _, r in d.iterrows():
            ax.errorbar(r.bits_per_question, r.alpha, yerr=r.alpha_sub_sd, fmt="o", ms=8, color=COLORS[r.lang], capsize=2)
            ax.annotate(r.lang, (r.bits_per_question, r.alpha), xytext=(6, 4), textcoords="offset points", fontsize=9)
        rho, p = stats.spearmanr(d.bits_per_question, d.alpha)
        ax.set_title(f"{model}: Spearman ρ = {rho:.2f} (p = {p:.2f}, n = {len(d)})", fontsize=10)
        ax.set_xlabel("bits to encode a parallel PolyMath question (lower = more competent)")
        ax.set_ylabel("α (PolyMath matrix)")
    fig.tight_layout()
    return fig


def hidden_vs_logit(table, hidden):
    """Final-layer hidden-state vs. logit-matrix effective rank. Hidden states are measured on the
    histories of the char (paper) runs, so the logit side uses the same protocol and samples."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, model in zip(axes, MODELS):
        d = table[(table.model == model) & (table.protocol == "char (paper)") & (table.seed == 0)]
        d = d.merge(hidden[hidden.model == model], on="lang")
        for _, r in d.iterrows():
            ax.plot(r.eff_rank_last, r.eff_rank_centered, "o", ms=8, color=COLORS[r.lang])
            ax.annotate(r.lang, (r.eff_rank_last, r.eff_rank_centered), xytext=(6, 4), textcoords="offset points", fontsize=9)
        rho, p = stats.spearmanr(d.eff_rank_last, d.eff_rank_centered)
        ax.set_title(f"{model}: Spearman ρ = {rho:.2f} (p = {p:.2f})", fontsize=10)
        ax.set_xlabel("final-layer hidden-state effective rank")
        ax.set_ylabel("logit-matrix effective rank (centered)")
    fig.tight_layout()
    return fig

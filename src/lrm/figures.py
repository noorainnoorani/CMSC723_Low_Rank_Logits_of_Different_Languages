"""Main report figures, drawn from results/tables/report_table.csv and results/measurements/.
They need no raw matrices, so they can be redrawn anywhere the repository is checked out."""
import json

import numpy as np
import pandas as pd
from scipy import stats

from .config import MEASUREMENTS, TABLES
from .style import COLORS, INK, MUTED, plt

MODELS = ["olmo2-1b", "qwen3-0.6b"]
WIKI_LANGS = ["en", "zh", "ja", "sw", "km", "te"]


def load_table():
    return pd.read_csv(TABLES / "report_table.csv")


def load_measurement(name):
    return pd.DataFrame(json.loads((MEASUREMENTS / f"{name}.json").read_text()))


def alpha_by_protocol(table, n=2000):
    """Show token counts and α gaps under two sampling rules for OLMo-2 1B."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.1), sharex=True)
    d = table[(table.model == "olmo2-1b") & (table.n == n) & (table.seed == 0)]
    char = d[d.protocol == "char (paper)"].set_index("lang").loc[WIKI_LANGS]
    token = d[d.protocol == "token window"].set_index("lang").loc[WIKI_LANGS]
    char_tokens = char.hist_tokens + char.fut_tokens
    char_gap = char.alpha - char.loc["en", "alpha"]
    token_gap = token.alpha - token.loc["en", "alpha"]
    positions = np.arange(len(WIKI_LANGS))
    axes[0].bar(positions, char_tokens, color="#245997", width=0.6)
    axes[1].bar(positions - 0.18, char_gap, width=0.32, color="#245997")
    axes[1].bar(positions + 0.18, token_gap, width=0.32, color="#d16b35")
    for ax, title, ylabel in zip(
        axes,
        ["Character-window input length", f"Gap in α vs. English\nEnglish α: {char.loc['en', 'alpha']:.3f} (char), {token.loc['en', 'alpha']:.3f} (token)"],
        ["Mean history + future tokens", "α(language) − α(English)"],
    ):
        ax.set_xticks(positions, WIKI_LANGS)
        ax.grid(axis="y", color="#dce2e8")
        ax.set_title(title, fontsize=13, weight="bold")
        ax.set_ylabel(ylabel, fontsize=12)
        ax.tick_params(labelsize=12)
        ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#245997", label="200-character window"),
                        Patch(color="#d16b35", label="48-token window")],
               loc="lower center", ncol=2, frameon=False, fontsize=12)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def alpha_vs_competence(table, bits):
    """α of the PolyMath matrices vs. bits needed to encode the same parallel question."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, model in zip(axes, MODELS):
        d = table[(table.model == model) & (table.protocol == "PolyMath (parallel)") & (table.n == 250) & (table.seed == 0)].merge(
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
        d = table[(table.model == model) & (table.protocol == "char (paper)") & (table.n == 300) & (table.seed == 0)]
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


ALL_MODELS = ["olmo2-1b", "olmo2-7b", "qwen3-0.6b", "qwen3-8b"]


def scale_and_model_size(table):
    """Separate n and model comparisons, holding protocol fixed to the token window."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    # Compare matrix sizes on the left and models on the right, using alpha for each language.
    x = np.arange(len(WIKI_LANGS))
    for model, color in [("olmo2-1b", INK), ("qwen3-0.6b", MUTED)]:
        for n, marker, style in [(300, "o", "--"), (2000, "s", "-")]:
            d = table[(table.model == model) & (table.protocol == "token window") & (table.n == n) & (table.seed == 0)].set_index("lang")
            axes[0].plot(x, d.loc[WIKI_LANGS, "alpha"], marker=marker, ls=style, color=color, label=f"{model}, n={n}")
    for model, marker, color in zip(ALL_MODELS, ["o", "s", "^", "D"], [INK, "#2a78d6", MUTED, "#eb6834"]):
        d = table[(table.model == model) & (table.protocol == "token window") & (table.n == 2000) & (table.seed == 0)].set_index("lang")
        axes[1].plot(x, d.loc[WIKI_LANGS, "alpha"], marker=marker, color=color, label=model)
    for ax in axes:
        ax.set_xticks(x, WIKI_LANGS); ax.set_ylabel("power-law exponent α"); ax.legend(frameon=False, fontsize=8)
    axes[0].set_title("Matrix size: fp32 pilot vs. bf16 scale-up", fontsize=10)
    axes[1].set_title("Model size: n=2000, bf16 throughout", fontsize=10)
    fig.tight_layout()
    return fig


def training_baseline(table):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, protocol in zip(axes, ["char (paper)", "token window"]):
        for untrained, marker, color in [(False, "o", INK), (True, "s", MUTED)]:
            label = protocol + (" · untrained" if untrained else "")
            d = table[(table.base_model == "olmo2-1b") & (table.protocol == label) & (table.n == 2000) & (table.seed == 0)].set_index("lang")
            ax.plot(range(len(WIKI_LANGS)), d.loc[WIKI_LANGS, "alpha"], marker=marker, color=color,
                    label="step 0" if untrained else "trained")
        ax.set_xticks(range(len(WIKI_LANGS)), WIKI_LANGS); ax.set_ylabel("power-law exponent α")
        ax.set_title(f"OLMo-2 1B, {protocol}, n=2000", fontsize=10); ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def rank_and_kl(table):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for model, marker, color in zip(ALL_MODELS, ["o", "s", "^", "D"], [INK, "#2a78d6", MUTED, "#eb6834"]):
        d = table[(table.model == model) & (table.protocol == "token window") & (table.n == 2000) & (table.seed == 0)].set_index("lang")
        axes[0].plot(range(len(WIKI_LANGS)), d.loc[WIKI_LANGS, "eff_rank_centered"] / 2000, marker=marker, color=color, label=model)
        axes[1].plot(range(len(WIKI_LANGS)), d.loc[WIKI_LANGS, "kl_r10"], marker=marker, color=color, label=model)
    for ax in axes:
        ax.set_xticks(range(len(WIKI_LANGS)), WIKI_LANGS); ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("centered effective rank / n"); axes[0].set_title("History-dependent spectral dimension", fontsize=10)
    axes[1].set_ylabel("mean KL at rank 10 (nats)"); axes[1].set_title("Restricted top-50-token distributions", fontsize=10)
    fig.suptitle("Wikipedia, token window, n=2000", fontsize=11)
    fig.tight_layout()
    return fig

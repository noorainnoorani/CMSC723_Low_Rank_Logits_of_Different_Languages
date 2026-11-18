"""Build Common Crawl comparisons for the slides from saved CSV tables.

No matrix analysis is rerun. The tokenization and Result 5 figures gain linear-axis
versions; Result 5 retains both raw and history-centered alpha.
Run: python scripts/report/common_crawl_linear.py
"""
import pandas as pd
from scipy.stats import spearmanr

from lrm.config import EXPLORE_FIGS, MAIN_FIGS, TABLES
from lrm.style import COLORS, INK, MUTED, plt


def resource_labels(ax, rows, metric, *, colored=False):
    """Spread labels for points near zero, retaining their exact coordinates."""
    ax.set_xlim(0, rows.cc_share_pct.max() * 1.1)
    ax.margins(y=0.12)
    bottom, top = ax.get_ylim()
    small = rows[rows.cc_share_pct < 1].sort_values(metric)
    positions = []
    for value in small[metric]:
        y = (value - bottom) / (top - bottom)
        positions.append(max(y, positions[-1] + 0.045) if positions else y)
    if positions and positions[-1] > 0.96:
        positions = [y - (positions[-1] - 0.96) for y in positions]
    for (_, row), y in zip(small.iterrows(), positions):
        ax.annotate(row.lang, (row.cc_share_pct, row[metric]),
                    xytext=(0.27, y), textcoords="axes fraction", fontsize=8,
                    color=COLORS[row.lang] if colored else INK,
                    arrowprops=dict(arrowstyle="-", color="#aaa9a4", lw=0.5))
    for _, row in rows[rows.cc_share_pct >= 1].iterrows():
        ax.annotate(row.lang, (row.cc_share_pct, row[metric]), xytext=(4, 2),
                    textcoords="offset points", fontsize=8,
                    color=COLORS[row.lang] if colored else INK)


def main():
    table = pd.read_csv(TABLES / "tokenization.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, x, y, xlabel, ylabel in [
        (axes[0], "effective_token_types", "step0_median", "effective token types (2^entropy, log)", "α at step 0"),
        (axes[1], "cc_share_pct", "trained_median", "Common Crawl share, % (linear)", "α trained"),
    ]:
        ax.scatter(table[x], table[y], color=[INK if g else MUTED for g in table.in_grid], s=22, zorder=3)
        if x == "cc_share_pct":
            resource_labels(ax, table, y)
        else:
            ax.set_xscale("log")
            for _, row in table.iterrows():
                ax.annotate(row.lang, (row[x], row[y]), xytext=(4, 2), textcoords="offset points", fontsize=8)
        rho, p = spearmanr(table[x], table[y])
        pv = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
        ax.set_title(f"Spearman ρ = {rho:+.2f} ({pv}, {len(table)} languages)", fontsize=10)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(MAIN_FIGS / "fig5_token_diversity_cc_linear.png", dpi=150)
    plt.close(fig)

    summary = pd.read_csv(TABLES / "summary.csv")
    data = summary[(summary.seed == 0) & (summary.protocol == "token window")
                   & (summary.n == 2000) & summary.model.str.startswith("olmo2")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    for metric, ax in zip(["alpha", "alpha_centered"], axes):
        for mi, (model, rows) in enumerate(data.groupby("model")):
            ax.plot(rows.cc_share_pct, rows[metric], ["o", "s"][mi], ms=8, color=MUTED,
                    mfc="white" if mi else MUTED, label=model, linestyle="none")
        resource_labels(ax, data, metric, colored=True)
        ax.set_xlabel("Common Crawl share (%) — linear")
        ax.set_ylabel(metric)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Power-law exponent vs. language resource level (token window, n=2000)", fontsize=11)
    fig.tight_layout()
    fig.savefig(EXPLORE_FIGS / "alpha_vs_resource_token-window_n2000_linear.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

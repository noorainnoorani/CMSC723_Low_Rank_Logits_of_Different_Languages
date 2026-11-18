"""Before/after alpha across the 23-language tokenization set.

Rows are languages sorted by step-0 alpha; open squares are step 0, filled circles
are trained, and the connecting line is the training shift. Red rows are the eight
byte-split scripts. Uses cached tokenization table only.
"""

import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from lrm.config import SUPP_FIGS, TABLES
from lrm.style import INK, MUTED

HIGH = "#c23b22"
LOW = "#4a6fa5"


def build():
    d = pd.read_csv(TABLES / "tokenization.csv")
    d["high"] = d.effective_token_types < 40
    d = d.sort_values("step0_median", ascending=True).reset_index(drop=True)
    n_low = int((~d.high).sum())

    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    fig.subplots_adjust(left=0.17, right=0.98, top=0.91, bottom=0.10)

    for i, r in d.iterrows():
        color = HIGH if r.high else LOW
        ax.plot(
            [r.step0_median, r.trained_median],
            [i, i],
            color=color,
            lw=2.2,
            alpha=0.8,
            zorder=2,
        )
        ax.scatter(
            r.step0_median,
            i,
            marker="s",
            s=30,
            facecolor="white",
            edgecolor=color,
            linewidth=1.2,
            zorder=3,
        )
        ax.scatter(
            r.trained_median,
            i,
            marker="o",
            s=30,
            facecolor=color,
            edgecolor=color,
            linewidth=1.0,
            zorder=3,
        )

    labels = [f"{r.lang}{'*' if r.in_grid else ''}" for _, r in d.iterrows()]
    ax.set_yticks(range(len(d)), labels, fontsize=8.5)
    for tick, lang in zip(ax.get_yticklabels(), d.lang):
        if d[d.lang == lang].in_grid.iloc[0]:
            tick.set_fontweight("bold")

    ax.axhline(n_low - 0.5, color="#bbbbbb", lw=0.8, ls="--")
    ax.set_xlim(0.10, 0.60)
    ax.set_xlabel("power-law exponent α", fontsize=10)
    ax.set_title(
        "Step 0 → trained, 23 languages (n=300, 5 seeds)", fontsize=11.5, weight="bold"
    )
    ax.grid(axis="x", color="#e6e5e0", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=9)

    handles = [
        Line2D([], [], marker="s", ls="", mfc="white", mec=MUTED, label="step 0"),
        Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, label="trained"),
        Line2D([], [], color=HIGH, lw=2, label="≥90% byte fragments"),
        Line2D([], [], color=LOW, lw=2, label="other scripts"),
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=7.5,
        loc="upper left",
        ncol=2,
        handletextpad=0.4,
        columnspacing=0.8,
    )

    SUPP_FIGS.mkdir(parents=True, exist_ok=True)
    out = SUPP_FIGS / "S11_step0_23langs.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    build()

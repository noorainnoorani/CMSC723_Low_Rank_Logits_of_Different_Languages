"""Render paper Fig. 6: trained alpha versus resource share, without delta.

Run: MPLCONFIGDIR=/tmp/lrm-matplotlib .venv/bin/python scripts/report/fig_resources_trained_alpha.py
Uses saved five-seed medians; writes results/figures/resource-share-and-training.{pdf,png}.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]


def main():
    data = pd.read_csv(ROOT / "results/tables/tokenization.csv")
    assert len(data) == 23 and data.lang.is_unique
    assert (data.trained_count == 5).all() and (data.cc_share_pct > 0).all()
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 7,
        "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#77838b", "axes.linewidth": .65,
        "axes.grid": True, "axes.axisbelow": True,
        "grid.color": "#dfe4e8", "grid.linewidth": .45, "pdf.fonttype": 42,
    }):
        fig, ax = plt.subplots(figsize=(3.02, 1.70))
        ax.scatter(data.cc_share_pct, data.trained_median,
                   s=7.5, color="#285f8d", edgecolors="none", zorder=3)
        en = data.set_index("lang").loc["en"]
        ax.annotate("en", (en.cc_share_pct, en.trained_median),
                    xytext=(3, 2), textcoords="offset points", fontsize=6.5)
        ax.set_xscale("log")
        ax.set(xlabel="Common Crawl language share (%)", ylabel="Trained α",
               xlim=(data.cc_share_pct.min() / 1.5, data.cc_share_pct.max() * 2),
               ylim=(.35, .595))
        ax.set_yticks([.4, .5])
        fig.subplots_adjust(left=.16, right=.98, bottom=.29, top=.98)
        out = ROOT / "results/figures/resource-share-and-training"
        for ext in ("pdf", "png"):
            fig.savefig(out.with_suffix("." + ext), dpi=300)
        plt.close(fig)
    print("Saved trained-alpha-only Fig. 6 from 23 unchanged five-seed medians.")


if __name__ == "__main__":
    main()

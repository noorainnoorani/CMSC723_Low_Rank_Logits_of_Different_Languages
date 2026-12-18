"""Render paper Fig. 7 from saved data, with raw alpha above byte fragments.

Run: MPLCONFIGDIR=/tmp/lrm-matplotlib .venv/bin/python scripts/report/fig_tokenization_step0.py
Writes results/figures/tokenization-and-step0.{pdf,png}; no model inference.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]


def main():
    data = pd.read_csv(ROOT / "results/tables/tokenization.csv")
    assert len(data) == 23 and data.lang.is_unique
    assert data.byte_fragment_share.is_monotonic_increasing
    assert (data.step0_count == 5).all() and (data.trained_count == 5).all()
    x = np.arange(len(data))
    style = {"font.family": "DejaVu Sans", "font.size": 7,
             "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
             "axes.spines.top": False, "axes.spines.right": False,
             "axes.edgecolor": "#77838b", "axes.linewidth": .65,
             "axes.axisbelow": True, "axes.grid": True,
             "grid.color": "#dfe4e8", "grid.linewidth": .45,
             "pdf.fonttype": 42}
    with plt.rc_context(style):
        fig, (alpha, fragments) = plt.subplots(
            2, 1, figsize=(3.02, 2.75), sharex=True,
            gridspec_kw={"height_ratios": [2.1, 1], "hspace": .12})
        # Same checkpoint medians, min/max bars, language order, and series colors.
        for ck, marker, color, dx, label in [
                ("step0", "s", "#b94b28", -.12, "Step 0"),
                ("trained", "o", "#285f8d", .12, "Trained")]:
            med = data[f"{ck}_median"]
            err = np.vstack([med - data[f"{ck}_min"], data[f"{ck}_max"] - med])
            assert (err >= 0).all()
            alpha.errorbar(x + dx, med, yerr=err, fmt=marker, color=color,
                           ms=3.2, capsize=1.3, elinewidth=.65, capthick=.65,
                           label=label)
        alpha.set_ylabel("Raw α")
        alpha.set_ylim(.115, .595)
        alpha.set_yticks([.2, .3, .4, .5])
        alpha.legend(frameon=False, loc="lower right", fontsize=7,
                     handletextpad=.5, labelspacing=.3)
        alpha.grid(axis="x", visible=False)
        fragments.bar(x, 100 * data.byte_fragment_share, color="#61727e", width=.7)
        fragments.set_ylabel("Byte fragments", fontsize=8)
        fragments.set_ylim(0, 105)
        fragments.set_yticks([0, 50, 100])
        fragments.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=100, decimals=0))
        fragments.set_xticks(x, data.lang, rotation=90)
        fragments.grid(axis="x", visible=False)
        fragments.set_xlim(-.65, len(data) - .35)
        fig.subplots_adjust(left=.19, right=.99, bottom=.16, top=.99)
        out = ROOT / "results/figures/tokenization-and-step0"
        for ext in ("pdf", "png"):
            fig.savefig(out.with_suffix("." + ext), dpi=300)
        plt.close(fig)
    print(f"Saved {out}.pdf and .png (23 languages, unchanged values/order)")


if __name__ == "__main__":
    main()

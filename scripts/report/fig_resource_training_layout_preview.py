"""Preview alternative figure layouts from saved checkpoint medians; no inference.

Run: .venv/bin/python scripts/report/fig_resource_training_layout_preview.py
Writes separate previews only. Does not replace the paper's figures or edit TeX.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "figures"
BLUE = "#376c9c"
ORANGE = "#bc693a"
GRAY = "#818d95"


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8.5,
        "axes.titleweight": "normal",
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#64727c",
        "axes.linewidth": .65,
        "axes.grid": True,
        "grid.color": "#e6e9ec",
        "grid.linewidth": .45,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
    })


def comparison(ax, data, title):
    ax.scatter(data.step0_median, data.trained_median, s=12, color=BLUE, zorder=3)
    ax.plot([.12, .44], [.12, .44], "--", color=GRAY, lw=.8)
    ax.text(.357, .345, "No change", color=GRAY, fontsize=7, rotation=34)
    for lang, offset in [("en", (-11, 5)), ("te", (4, 3))]:
        row = data.set_index("lang").loc[lang]
        ax.annotate(lang, (row.step0_median, row.trained_median),
                    xytext=offset, textcoords="offset points", fontsize=7)
    en = data.set_index("lang").loc["en"]
    ax.annotate("", xy=(en.step0_median, en.trained_median),
                xytext=(en.step0_median, en.step0_median),
                arrowprops={"arrowstyle": "<->", "color": "#35434c", "lw": .9})
    ax.annotate(r"$\Delta\alpha$", (en.step0_median, (en.trained_median + en.step0_median) / 2),
                xytext=(5, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set(xlim=(.12, .44), ylim=(.12, .60), xlabel=r"Step-0 $\alpha$",
           ylabel=r"Trained $\alpha$")
    ax.set_title(title, loc="left", pad=7)


def resource(ax, data, column, ylabel, title, color):
    ax.scatter(data.cc_share_pct, data[column], s=11, color=color, zorder=3)
    en = data.set_index("lang").loc["en"]
    ax.annotate("en", (en.cc_share_pct, en[column]), xytext=(4, 1),
                textcoords="offset points", fontsize=7)
    ax.set_xscale("log")
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Common Crawl language share (%)")
    ax.set_title(title, loc="left", pad=7)
    ax.margins(x=.10, y=.16)


def save(fig, name):
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{suffix}", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    style()
    data = pd.read_csv(ROOT / "results" / "tables" / "tokenization.csv")
    assert len(data) == 23 and data.lang.is_unique
    assert (data.step0_count == 5).all() and (data.trained_count == 5).all()
    assert (data.cc_share_pct > 0).all()
    data["delta"] = data.trained_median - data.step0_median
    np.testing.assert_allclose(data.delta, data.gain_median)
    OUT.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(3.15, 2.50), layout="constrained")
    comparison(ax, data, r"Trained and step-0 $\alpha$")
    save(fig, "resource_training_comparison_preview")

    fig, axes = plt.subplots(3, 1, figsize=(3.15, 5.85), layout="constrained",
                             gridspec_kw={"height_ratios": [1.25, 1, 1]})
    comparison(axes[0], data, r"(a) Trained and step-0 $\alpha$")
    resource(axes[1], data, "trained_median", r"Trained $\alpha$",
             r"(b) Language resources and trained $\alpha$", BLUE)
    resource(axes[2], data, "delta", r"$\Delta\alpha$ (trained $-$ step 0)",
             r"(c) Language resources and $\Delta\alpha$", ORANGE)
    save(fig, "resource_training_three_panel_preview")

    # Alternative to the existing Fig. 7: retain the step-0 values alongside
    # fragmentation, while letting the independent comparison show trained values.
    ordered = data.sort_values("byte_fragment_share", kind="stable")
    x = np.arange(len(ordered))
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(3.15, 2.65), sharex=True,
                                     layout="constrained", height_ratios=[1, 1.45])
    top.bar(x, 100 * ordered.byte_fragment_share, color=GRAY, width=.7)
    top.set(ylabel="Byte fragments (%)", ylim=(0, 105))
    top.set_title("Byte fragmentation and step-0 α", loc="left", pad=7)
    err = np.vstack([ordered.step0_median - ordered.step0_min,
                     ordered.step0_max - ordered.step0_median])
    bottom.errorbar(x, ordered.step0_median, yerr=err, fmt="o", ms=2.5,
                    capsize=1.4, color=BLUE, elinewidth=.7)
    bottom.set_ylabel(r"Step-0 $\alpha$")
    bottom.set_xticks(x, ordered.lang, rotation=90)
    bottom.tick_params(axis="x", labelsize=6)
    bottom.set_xlabel("Language (ordered by byte-fragment share)")
    save(fig, "fragmentation_step0_only_preview")
    print(f"Saved three independent layout previews to {OUT}")
    print("23 languages; five-seed medians; original paper figures and main.tex unchanged.")


if __name__ == "__main__":
    main()

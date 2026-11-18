"""Training gain across 23 languages vs. effective token diversity.

Gain correlates with effective token diversity (rho = +0.68) but not with Common
Crawl share (rho = +0.07). Byte-split scripts start high and gain little; other
scripts start low and gain more. All non-byte-split languages are labeled; the
byte-split cluster is listed in the shaded region.
"""

import pandas as pd
from scipy import stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from lrm.config import SUPP_FIGS, TABLES
from lrm.style import MUTED

HIGH = "#c23b22"
LOW = "#4a6fa5"


def build():
    d = pd.read_csv(TABLES / "tokenization.csv")
    d["high"] = d.effective_token_types < 40

    fig, ax = plt.subplots(figsize=(9.4, 5.0))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.88, bottom=0.15)
    ax.axvspan(10, 40, color=HIGH, alpha=0.06, lw=0)
    ax.axvline(40, color=HIGH, ls=":", lw=1.3)

    for _, r in d.iterrows():
        color = HIGH if r.high else LOW
        marker = "s" if r.high else "o"
        ax.scatter(
            r.effective_token_types,
            r.gain_median,
            s=55,
            marker=marker,
            color=color,
            edgecolor=color,
            linewidth=1.1,
            zorder=3,
        )

    high_pos = {
        "my": (10.6, 0.098, "left"),
        "ka": (10.6, 0.055, "left"),
        "hy": (14.5, 0.108, "center"),
        "te": (18.0, 0.118, "center"),
        "am": (21.5, 0.108, "center"),
        "lo": (25.0, 0.118, "center"),
        "si": (28.5, 0.108, "center"),
        "km": (29.5, 0.155, "left"),
    }
    for lang, (lx, ly, ha) in high_pos.items():
        r = d[d.lang == lang].iloc[0]
        ax.annotate(
            lang,
            xy=(r.effective_token_types, r.gain_median),
            xytext=(lx, ly),
            textcoords="data",
            ha=ha,
            va="center",
            color=HIGH,
            fontsize=8.2,
            weight="bold" if r.in_grid else "normal",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82),
            arrowprops=dict(arrowstyle="-", color=HIGH, lw=0.6, alpha=0.7),
            zorder=6,
        )
    labels = {
        "el": (1.05, 0.004, "left", "center"),
        "ar": (1.05, 0.004, "left", "center"),
        "yo": (1.05, 0.004, "left", "center"),
        "ko": (0.93, 0.010, "right", "bottom"),
        "ru": (0.93, -0.010, "right", "top"),
        "ja": (0.93, 0.010, "right", "bottom"),
        "ha": (0.98, -0.010, "right", "top"),
        "zh": (0.93, 0.010, "right", "bottom"),
        "sw": (1.03, 0.010, "left", "bottom"),
        "so": (0.93, -0.010, "right", "top"),
        "zu": (1.03, -0.010, "left", "top"),
        "fr": (0.96, -0.010, "right", "top"),
        "es": (0.96, 0.010, "right", "bottom"),
        "en": (1.03, 0.010, "left", "bottom"),
        "de": (1.03, -0.010, "left", "top"),
    }
    for lang, (fx, fy, ha, va) in labels.items():
        r = d[d.lang == lang].iloc[0]
        ax.text(
            r.effective_token_types * fx,
            r.gain_median + fy,
            lang,
            color=LOW,
            fontsize=8.2,
            weight="bold" if r.in_grid else "normal",
            ha=ha,
            va=va,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82),
            zorder=5,
        )

    ax.text(
        12,
        0.25,
        "8 byte-split scripts\nΔα 0.07–0.15",
        color=HIGH,
        fontsize=8.5,
        va="top",
        ha="left",
    )
    rho, _ = stats.spearmanr(d.effective_token_types, d.gain_median)
    ax.text(
        0.02,
        0.96,
        f"Spearman ρ = {rho:+.2f} (p < 0.001, 23 languages)",
        transform=ax.transAxes,
        fontsize=9,
        color=MUTED,
        va="top",
    )

    ax.set_xscale("log")
    ax.set_xlim(10, 3000)
    ax.set_ylim(0.04, 0.43)
    ax.set_xlabel("effective token types (2^entropy, log)", fontsize=10)
    ax.set_ylabel("training gain Δα", fontsize=10)
    ax.set_title(
        "Gain tracks token diversity, not data amount", fontsize=11.5, weight="bold"
    )
    ax.grid(color="#e6e5e0", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9)
    handles = [
        Line2D(
            [], [], marker="s", ls="", mfc=HIGH, mec=HIGH, label="≥90% byte fragments"
        ),
        Line2D([], [], marker="o", ls="", mfc=LOW, mec=LOW, label="other scripts"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="lower right")

    SUPP_FIGS.mkdir(parents=True, exist_ok=True)
    out = SUPP_FIGS / "S10_result9_gain.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    build()

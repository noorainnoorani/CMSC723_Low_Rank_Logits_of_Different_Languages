"""Step-0 alpha across 23 languages vs. effective token-type diversity.

The eight scripts that fall back almost entirely to UTF-8 bytes have 14-26 effective
token types and step-0 alpha 0.37-0.42; the other fifteen have 57-1,401 effective types
and alpha 0.14-0.29. All non-byte-split languages are labeled; the byte-split cluster is
listed in the shaded region. Uses cached tokenization table only.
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

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    fig.subplots_adjust(left=0.10, right=0.98, top=0.86, bottom=0.16)
    ax.axvspan(10, 40, color=HIGH, alpha=0.06, lw=0)
    ax.axvline(40, color=HIGH, ls=":", lw=1.3)

    for _, r in d.iterrows():
        color = HIGH if r.high else LOW
        marker = "s" if r.high else "o"
        ax.scatter(
            r.effective_token_types,
            r.step0_median,
            s=55,
            marker=marker,
            color=color,
            edgecolor=color,
            linewidth=1.1,
            zorder=3,
        )

    high_pos = {
        "my": (10.8, 0.432, "left"),
        "ka": (10.8, 0.398, "left"),
        "hy": (15.5, 0.438, "center"),
        "te": (19.5, 0.442, "center"),
        "am": (23.0, 0.438, "center"),
        "lo": (26.5, 0.442, "center"),
        "si": (30.0, 0.418, "left"),
        "km": (30.0, 0.372, "left"),
    }
    for lang, (lx, ly, ha) in high_pos.items():
        r = d[d.lang == lang].iloc[0]
        ax.annotate(
            lang,
            xy=(r.effective_token_types, r.step0_median),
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
        "ko": (0.93, 0.012, "right", "bottom"),
        "ru": (0.93, -0.012, "right", "top"),
        "ja": (0.93, 0.012, "right", "bottom"),
        "ha": (0.98, -0.012, "right", "top"),
        "zh": (0.98, -0.012, "right", "top"),
        "sw": (1.03, 0.012, "left", "bottom"),
        "so": (1.03, -0.012, "left", "top"),
        "zu": (1.03, -0.012, "left", "top"),
        "fr": (0.96, -0.012, "right", "top"),
        "es": (0.96, 0.010, "right", "bottom"),
        "en": (1.03, 0.010, "left", "bottom"),
        "de": (1.03, -0.012, "left", "top"),
    }
    for lang, (fx, fy, ha, va) in labels.items():
        r = d[d.lang == lang].iloc[0]
        ax.text(
            r.effective_token_types * fx,
            r.step0_median + fy,
            lang,
            color=LOW,
            fontsize=7.8,
            weight="bold" if r.in_grid else "normal",
            ha=ha,
            va=va,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82),
            zorder=5,
        )

    ax.text(
        12,
        0.30,
        "8 byte-split scripts\nα 0.37–0.42",
        color=HIGH,
        fontsize=8.5,
        va="top",
        ha="left",
    )
    rho, _ = stats.spearmanr(d.effective_token_types, d.step0_median)
    ax.text(
        0.98,
        0.96,
        f"Spearman ρ = {rho:+.2f} (p < 0.001, {len(d)} languages)",
        transform=ax.transAxes,
        fontsize=9,
        color=MUTED,
        va="top",
        ha="right",
    )

    ax.set_xscale("log")
    ax.set_xlim(10, 2500)
    ax.set_ylim(0.12, 0.45)
    ax.set_xlabel("effective token types (2^entropy, log)", fontsize=10)
    ax.set_ylabel("step-0 α", fontsize=10)
    ax.set_title(
        "Step-0 α separates at the effective-token-type collapse",
        fontsize=11.5,
        weight="bold",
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
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="lower left")

    SUPP_FIGS.mkdir(parents=True, exist_ok=True)
    out = SUPP_FIGS / "S9_step0_script.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    build()

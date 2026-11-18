"""Draw the step-0 / trained-alpha story for OLMo-2 1B on Wikipedia.

Character windows preserve the step-0/tokenization ordering; fixed token windows
remove that gradient and pull the non-English languages to a common ceiling. Uses
cached summaries only.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

from lrm.config import SUPP_FIGS, TABLES
from lrm.style import COLORS, MUTED

LANGS = ["en", "zh", "ja", "sw", "km", "te"]
STEP0 = "olmo2-1b@stage1-step0-tokens0B"
MODEL = "olmo2-1b"
N = 2000


def _condition(table, train_protocol, step0_protocol):
    tr = table[
        (table.model == MODEL)
        & (table.protocol == train_protocol)
        & (table.n == N)
        & (table.seed == 0)
    ].set_index("lang")
    st = table[
        (table.model == STEP0)
        & (table.protocol == step0_protocol)
        & (table.n == N)
        & (table.seed == 0)
    ].set_index("lang")
    out = pd.DataFrame(
        {"step0": st.loc[LANGS, "alpha"], "trained": tr.loc[LANGS, "alpha"]}
    )
    out["delta"] = out.trained - out.step0
    return out


def build():
    table = pd.read_csv(TABLES / "report_table.csv")
    token = _condition(table, "token window", "token window · untrained")
    char = _condition(table, "char (paper)", "char (paper) · untrained")
    ceiling = token.loc[[l for l in LANGS if l != "en"], "trained"].mean()
    rho_char = stats.spearmanr(char.step0, char.trained).statistic

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.1), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.84, bottom=0.15, wspace=0.12)

    panels = [
        (axes[0], char, "Character window: tokenization gradient persists", "right"),
        (axes[1], token, "Token window: non-English languages converge", "left"),
    ]
    for ax, data, title, side in panels:
        for lang in LANGS:
            y = [data.loc[lang, "step0"], data.loc[lang, "trained"]]
            col = COLORS[lang]
            ax.plot([0, 1], y, color=col, lw=2.0, marker="o", ms=5, zorder=2)
            if side == "right":
                ax.text(
                    1.045,
                    y[1],
                    lang,
                    color=col,
                    fontsize=10.5,
                    weight="bold",
                    ha="left",
                    va="center",
                )
            else:
                ax.text(
                    -0.045,
                    y[0],
                    lang,
                    color=col,
                    fontsize=10.5,
                    weight="bold",
                    ha="right",
                    va="center",
                )
        ax.set_xlim(-0.25, 1.28)
        ax.set_ylim(0.20, 0.65)
        ax.set_xticks([0, 1], ["step 0", "trained"])
        ax.set_title(title, fontsize=11.5, weight="bold")
        ax.grid(axis="y", color="#e6e5e0", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=10)

    axes[0].set_ylabel("power-law exponent α", fontsize=11)
    axes[0].text(
        0.03,
        0.61,
        f"Spearman ρ = {rho_char:.2f}\nstep-0 order survives",
        fontsize=9.5,
        color=MUTED,
        va="top",
        ha="left",
    )
    axes[1].axhline(ceiling, color=COLORS["zh"], ls=":", lw=1.5, zorder=0)
    axes[1].text(
        0.03,
        ceiling + 0.010,
        f"non-English ceiling = {ceiling:.3f}",
        color=COLORS["zh"],
        fontsize=9.5,
        ha="left",
        va="bottom",
    )

    fig.suptitle(
        "OLMo-2 1B · Wikipedia · n=2000 · seed 0", fontsize=12.5, weight="bold", y=0.985
    )
    SUPP_FIGS.mkdir(parents=True, exist_ok=True)
    out = SUPP_FIGS / "S8_step0_ceiling.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return token, char, ceiling, rho_char


if __name__ == "__main__":
    token, char, ceiling, rho_char = build()
    print(token.round(4).to_string())
    print(char.round(4).to_string())
    print(
        f"non-English token ceiling: {ceiling:.4f}; character-window Spearman rho: {rho_char:.3f}"
    )

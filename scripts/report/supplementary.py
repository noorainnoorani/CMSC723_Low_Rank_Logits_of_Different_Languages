"""Supplementary figures that document design decisions (precision, n, k, length control)."""
import json
import numpy as np
from lrm.arrays import array_exists, load_array
from lrm.analysis import fit_power_law, normalized_sv, singular_values
from lrm.config import MATRIX_DIR, PRECISION_DIR, SUPP_FIGS
from lrm.runs import load_runs
from lrm.style import COLORS, INK, MUTED, ordered, plt

FIG = SUPP_FIGS; FIG.mkdir(parents=True, exist_ok=True)
notes = json.loads((PRECISION_DIR / "notes.json").read_text())


def main_runs(model="olmo2-1b", seed=0):
    """Paper-protocol Wikipedia runs of one trained model, keyed by language."""
    runs = {m["lang"]: (m, npy) for m, npy in load_runs()
            if m["model"] == model and m["protocol"] == "char (paper)" and m["seed"] == seed
            and m["n_hist"] == 300 and m.get("dtype", "float32") == "bfloat16"}
    return {l: runs[l] for l in ordered(runs)}


# S1. Numeric precision
pdir = PRECISION_DIR
if array_exists(pdir / "precision_fp32.npy"):
    ref = load_array(pdir / "precision_fp32.npy")
    s_ref = singular_values(ref)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    ax.loglog(np.arange(1, len(s_ref) + 1), s_ref / s_ref[0], color=INK, label="fp32 matrix (signal)")
    info = json.loads((pdir / "precision.json").read_text())
    for setting, c in [("tf32", "#eda100"), ("bf16", "#eb6834")]:
        M = load_array(pdir / f"precision_{setting}.npy")
        sd = singular_values(M - ref)
        rel = float(np.linalg.norm(M - ref) / np.linalg.norm(ref))
        ax.loglog(np.arange(1, len(sd) + 1), sd / s_ref[0], color=c, label=f"{setting} − fp32 (error), rel. {rel:.1%}")
        notes[f"precision_rel_err_{setting}"] = rel
        notes[f"precision_seconds_{setting}"] = info[setting]["seconds"]
    notes["precision_seconds_fp32"] = info["fp32"]["seconds"]
    notes["kv_cache_max_abs_diff_fp32"] = info["kv_cache_max_abs_diff_fp32"]
    ax.set_xlabel("index i"); ax.set_ylabel("σᵢ / σ₁(fp32)")
    ax.set_title("Reduced-precision error vs. the signal spectrum", fontsize=10); ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    sets = ["fp32", "tf32", "bf16"]
    secs = [info[s]["seconds"] for s in sets]
    alphas = [fit_power_law(normalized_sv(load_array(pdir / f"precision_{s}.npy")))[0] for s in sets]
    bars = ax.bar(sets, secs, color=[INK, "#eda100", "#eb6834"], width=0.5)
    for b, a in zip(bars, alphas):
        ax.annotate(f"α={a:.3f}", (b.get_x() + b.get_width() / 2, b.get_height()), ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("seconds for a 60×(200·50) matrix"); ax.set_title("Cost of each setting (and fitted α)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "S1_precision.png", dpi=150); plt.close(fig)

runs = main_runs()
if runs:
    # S2. Use existing submatrix summaries and measured construction times, without new SVDs.
    large = {m["lang"]: (m, p) for m, p in load_runs()
             if m["model"] == "olmo2-1b" and m["protocol"] == "char (paper)" and m["n_hist"] == 2000}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for lang in ordered(runs):
        old = notes["alpha_vs_n"][lang]
        axes[0].plot([int(x) for x in old], list(old.values()), ":", color=COLORS[lang], alpha=0.65)
        meta, _ = large[lang]
        summary = json.loads((MATRIX_DIR.parent / "summary_cache" / f"{meta['tag']}.json").read_text())
        points = [(v["shape"][0], v["alpha"]) for v in summary["downsized"].values()]
        points.append((2000, summary["alpha"]))
        points.sort()
        axes[0].plot([x for x, _ in points], [y for _, y in points], "o-", ms=4, color=COLORS[lang], label=lang)
        axes[1].loglog([300, 2000], [runs[lang][0]["seconds"] / 3600, meta["seconds"] / 3600],
                       "o-", ms=4, color=COLORS[lang], label=lang)
    axes[0].set_xscale("log"); axes[0].set_xlabel("histories = futures in submatrix")
    axes[0].set_ylabel("fitted α"); axes[0].set_title("Dotted: n=300 pilot; solid: n=2000 scale-up", fontsize=10)
    axes[1].set_xlabel("histories = futures"); axes[1].set_ylabel("recorded construction hours")
    axes[1].set_title("Measured elapsed times; hardware/load differ", fontsize=10)
    for ax in axes: ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "S2_size_and_cost.png", dpi=150); plt.close(fig)

    # S4. The stored pilot k-sensitivity calculation is reused exactly.
    fig, ax = plt.subplots(figsize=(5, 4))
    for lang in ordered(runs):
        values = notes["alpha_vs_k"][lang]
        ax.plot([int(k) for k in values], list(values.values()), "o-", ms=5, color=COLORS[lang], label=lang)
    ax.set_xscale("log"); ax.set_xticks([5, 10, 20, 50], ["5", "10", "20", "50"])
    ax.set_xlabel("k (top tokens per future)"); ax.set_ylabel("fitted α")
    ax.set_title("Pilot sensitivity to k (n=300, bf16)", fontsize=10); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "S4_k_sensitivity.png", dpi=150); plt.close(fig)

    # S5. Length control: equal characters, unequal tokens.
    fig, ax = plt.subplots(figsize=(6, 4))
    langs = list(runs)
    x = np.arange(len(langs))
    for off, key, lab, hatch in [(-0.2, "hist", "history", None), (0.2, "fut", "future", "//")]:
        chars = [np.mean(runs[l][0][f"{key}_chars_actual"]) for l in langs]
        toks = [np.mean(runs[l][0][f"{key}_tokens"]) for l in langs]
        ax.bar(x + off, toks, width=0.38, color=[COLORS[l] for l in langs], hatch=hatch, edgecolor="white", label=f"{lab} tokens")
        for xi, c in zip(x + off, chars):
            ax.plot([xi - 0.17, xi + 0.17], [c, c], color=INK, lw=1.5)
    ax.plot([], [], color=INK, lw=1.5, label="mean characters")
    ax.set_xticks(x, langs); ax.set_ylabel("mean length")
    ax.set_title("Same character budget, very different token counts (OLMo-2 tokenizer)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "S5_length_control.png", dpi=150); plt.close(fig)

(PRECISION_DIR / "notes.json").write_text(json.dumps(notes, indent=1))
print(json.dumps(notes, indent=1)[:2000])

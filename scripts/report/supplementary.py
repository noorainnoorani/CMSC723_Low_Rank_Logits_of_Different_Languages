"""Supplementary figures that document design decisions (precision, n, k, length control)."""
import json
import numpy as np
from lrm.analysis import fit_power_law, normalized_sv, singular_values
from lrm.config import PRECISION_DIR, SUPP_FIGS
from lrm.runs import load_runs
from lrm.style import COLORS, INK, MUTED, ordered, plt

FIG = SUPP_FIGS; FIG.mkdir(parents=True, exist_ok=True)
notes = {}


def main_runs(model="olmo2-1b", seed=0):
    """Paper-protocol Wikipedia runs of one trained model, keyed by language."""
    runs = {m["lang"]: (m, npy) for m, npy in load_runs()
            if m["model"] == model and m["protocol"] == "char (paper)" and m["seed"] == seed}
    return {l: runs[l] for l in ordered(runs)}


# S1. Numeric precision
pdir = PRECISION_DIR
if (pdir / "precision_fp32.npy").exists():
    ref = np.load(pdir / "precision_fp32.npy")
    s_ref = singular_values(ref)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    ax.loglog(np.arange(1, len(s_ref) + 1), s_ref / s_ref[0], color=INK, label="fp32 matrix (signal)")
    info = json.loads((pdir / "precision.json").read_text())
    for setting, c in [("tf32", "#eda100"), ("bf16", "#eb6834")]:
        M = np.load(pdir / f"precision_{setting}.npy")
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
    alphas = [fit_power_law(normalized_sv(np.load(pdir / f"precision_{s}.npy")))[0] for s in sets]
    bars = ax.bar(sets, secs, color=[INK, "#eda100", "#eb6834"], width=0.5)
    for b, a in zip(bars, alphas):
        ax.annotate(f"α={a:.3f}", (b.get_x() + b.get_width() / 2, b.get_height()), ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("seconds for a 60×(200·50) matrix"); ax.set_title("Cost of each setting (and fitted α)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "S1_precision.png", dpi=150); plt.close(fig)

runs = main_runs()
if runs:
    # S2. Size dependence of alpha (downsizing as in the paper) -> compare languages at equal n only.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    for lang, (meta, path) in runs.items():
        M = np.load(path); k = meta["k"]; nH, nF = meta["n_hist"], meta["n_fut"]
        xs, ys = [], []
        for f in [16, 8, 4, 2, 1]:
            h_, f_ = int(round(nH / np.sqrt(f))), int(round(nF / np.sqrt(f)))
            xs.append(h_); ys.append(fit_power_law(normalized_sv(M[:h_, :f_ * k]))[0])
        ax.plot(xs, ys, "o-", ms=5, color=COLORS[lang], label=lang)
        notes.setdefault("alpha_vs_n", {})[lang] = dict(zip(xs, ys))
    ax.axhline(0.5, color=MUTED, lw=1, ls="--"); ax.text(xs[0], 0.505, "α = 1/2", color=MUTED, fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("|H| = |F| (submatrix)"); ax.set_ylabel("fitted α")
    ax.set_title("α grows with matrix size → compare languages at equal n", fontsize=10); ax.legend(frameon=False, fontsize=8)

    # S3. Cost: measured time at n=300 and projected (∝ n²) for larger n.
    ax = axes[1]
    ns = np.array([100, 300, 1000, 3000, 10000])
    for lang, (meta, _) in runs.items():
        t300 = meta["seconds"] / 3600
        ax.loglog(ns, t300 * (ns / meta["n_hist"]) ** 2, "-", color=COLORS[lang], label=f"{lang} ({meta['seconds']/60:.0f} min @ n={meta['n_hist']})")
    ax.axvline(300, color=MUTED, lw=1, ls="--"); ax.axhline(24, color=MUTED, lw=1, ls=":")
    ax.text(320, 2, "chosen n = 300", color=MUTED, fontsize=8, rotation=90)
    ax.text(105, 28, "1 day", color=MUTED, fontsize=8)
    ax.set_xlabel("n = |H| = |F|"); ax.set_ylabel("GPU hours per (model, language), fp32")
    ax.set_title("Compute cost scales as n² (OLMo-2 1B, RTX 5070)", fontsize=10); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "S2_size_and_cost.png", dpi=150); plt.close(fig)

    # S4. Sensitivity to k (top-k columns are stored in rank order, so the first k' are the top-k')
    fig, ax = plt.subplots(figsize=(5, 4))
    for lang, (meta, path) in runs.items():
        M = np.load(path).reshape(meta["n_hist"], meta["n_fut"], meta["k"])
        ks = [5, 10, 20, 50]
        al = [fit_power_law(normalized_sv(M[:, :, :kk].reshape(meta["n_hist"], -1)))[0] for kk in ks]
        ax.plot(ks, al, "o-", ms=5, color=COLORS[lang], label=lang)
        notes.setdefault("alpha_vs_k", {})[lang] = dict(zip(ks, al))
    ax.set_xscale("log"); ax.set_xticks([5, 10, 20, 50], ["5", "10", "20", "50"])
    ax.set_xlabel("k (top tokens per future)"); ax.set_ylabel("fitted α")
    ax.set_title("Sensitivity of α to k", fontsize=10); ax.legend(frameon=False, fontsize=8)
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

"""Overlay the singular-value spectra of several logit matrices.

Each path may be
  - a summary JSON from results/summary_cache/ (uses its "sv" / "sv_centered" lists),
  - a run JSON from results/matrices/ (looks up summary_cache/<tag>.json, else <tag>.npy), or
  - a raw .npz or legacy .npy matrix (singular values are computed here).

Singular values are divided by sqrt(#entries) = n*sqrt(k) (the matrix is n x nk), as in analyze.py,
so runs of different n are comparable.

Examples:
  uv run python scripts/plot_singular_values.py \
      results/summary_cache/wikipedia_olmo2-1b_en_tokens12-48_H300_F300_k50_s0.json \
      results/summary_cache/wikipedia_olmo2-1b_en_tokens12-48_H2000_F2000_k50_s0_bfloat16.json \
      --out results/figures/sv_en_n300_vs_n2000.png
  uv run python scripts/plot_singular_values.py A.json B.json --labels "n=300" "n=2000" --relative-rank --centered
With no paths, the PATHS list below is used.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.legend_handler import HandlerTuple
from lrm.arrays import array_exists, array_path, load_array
from lrm.analysis import fit_line, fit_power_law, fit_power_law_centered, normalized_sv
from lrm.config import MATRIX_DIR
from lrm.style import COLORS, INK, MUTED, plt

# Default inputs when no paths are given on the command line (edit freely).
PATHS = [
    "results/summary_cache/wikipedia_olmo2-1b_en_tokens12-48_H300_F300_k50_s0_bfloat16.json",
    "results/summary_cache/wikipedia_olmo2-1b_en_tokens12-48_H2000_F2000_k50_s0_bfloat16.json",
]
OUT = "results/figures/singular_values.png"
# Multiple runs of the same language share a color and use different point shapes.
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">"]


def load_sv(path, centered):
    """Return (singular values, run metadata or {}) for one input path."""
    path = Path(path)
    key = "sv_centered" if centered else "sv"
    if path.suffix in (".npy", ".npz"):
        M = load_array(path)
        if centered:
            M = M - M.mean(0)
        meta_path = path.with_suffix(".json")
        return normalized_sv(M), json.loads(meta_path.read_text()) if meta_path.exists() else {}
    data = json.loads(path.read_text())
    if key in data:  # summary_cache JSON; run metadata lives next to the matrix
        meta_path = MATRIX_DIR / path.name
        return np.array(data[key]), json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if "tag" in data:  # run metadata JSON from results/matrices/
        cache = MATRIX_DIR.parent / "summary_cache" / f"{data['tag']}.json"
        if cache.exists():
            return np.array(json.loads(cache.read_text())[key]), data
        npy = array_path(path.with_suffix(".npz"))
        if array_exists(npy):
            return load_sv(npy, centered)[0], data
        raise FileNotFoundError(f"{path}: neither {cache} nor {npy} exists (fetch them from the HPC)")
    raise ValueError(f"{path}: no '{key}' list and no 'tag' field")


# Run fields shown in labels/titles, in this order (formatter per field).
FIELDS = {
    "model": lambda m: m["model"],
    "lang": lambda m: m["lang"],
    "span": lambda m: f"{m['units']} {m['l_min']}-{m['l_max']}",
    "n": lambda m: f"n={m['n_hist']}",
    "k": lambda m: f"k={m['k']}",
    "seed": lambda m: f"seed {m['seed']}",
    "dtype": lambda m: m.get("dtype", "float32"),
}


def describe(metas):
    """Split run fields into a shared title and per-run labels showing only what differs."""
    if not all(metas):
        return None, [None] * len(metas)
    vals = {f: [fmt(m) for m in metas] for f, fmt in FIELDS.items()}
    common = [v[0] for v in vals.values() if len(set(v)) == 1]
    differ = [f for f, v in vals.items() if len(set(v)) > 1] or ["n"]
    return ", ".join(common), [", ".join(vals[f][j] for f in differ) for j in range(len(metas))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", default=PATHS, help="summary/run JSON or .npz/.npy matrices")
    ap.add_argument("--labels", nargs="+", help="legend labels, one per path (default: the fields that differ)")
    ap.add_argument("--centered", action="store_true", help="plot the column-centered spectrum")
    ap.add_argument("--relative-rank", action="store_true", help="x axis = i/n instead of i")
    ap.add_argument("--min-rank", type=int, default=1,
                    help="first rank drawn; 2 hides sigma_1 (excluded from the fit anyway) and zooms the y axis")
    ap.add_argument("--no-alpha", action="store_true", help="omit the fitted power-law exponent from labels")
    ap.add_argument("--no-fit", action="store_true", help="do not draw the fitted power-law curves")
    ap.add_argument("--marker-size", type=float, default=7, help="scatter marker area (points^2)")
    ap.add_argument("--title", default=None, help="default: the run fields shared by all inputs")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--out", default=OUT, help="output image; a .png also gets a vector .pdf next to it")
    args = ap.parse_args()
    if args.labels and len(args.labels) != len(args.paths):
        ap.error(f"--labels needs {len(args.paths)} entries, got {len(args.labels)}")

    runs = [load_sv(p, args.centered) for p in args.paths]
    title, auto_labels = describe([m for _, m in runs])
    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(figsize=(7, 4.8))
    handles, hidden = [], []
    lang_counts = {}
    for j, ((s, meta), path) in enumerate(zip(runs, args.paths)):
        lang = meta.get("lang")
        color = COLORS[lang] if lang else MUTED
        marker = MARKERS[lang_counts.get(lang, 0) % len(MARKERS)]
        lang_counts[lang] = lang_counts.get(lang, 0) + 1
        label = (args.labels[j] if args.labels else auto_labels[j]) or Path(path).stem
        alpha, beta, c = (fit_power_law_centered if args.centered else fit_power_law)(s)
        if not args.no_alpha:
            label += f"   α = {alpha:.3f}"
        n = len(s)
        i = np.arange(1, n + 1)
        keep = i >= args.min_rank
        x = i / n if args.relative_rank else i
        pts = ax.scatter(x[keep], s[keep], s=args.marker_size, color=color, marker=marker,
                         alpha=0.85, linewidths=0, zorder=2)
        handle = [pts]
        if not args.no_fit:
            # Paper fit (sigma_1 dropped, rest renumbered over the nonzero spectrum), drawn at the original ranks.
            fi, fit = fit_line(s, centered=args.centered)
            fit, fi = fit[fi >= args.min_rank], fi[fi >= args.min_rank]
            dark = tuple(0.5 * v for v in to_rgb(color))  # darker shade of the series; thin dashes keep points visible
            (line,) = ax.plot(fi / n if args.relative_rank else fi, fit, color=dark, lw=1.3, ls=(0, (5, 2.5)),
                              zorder=3)
            handle.append(line)
        handles.append((tuple(handle), label))
        hidden.append((auto_labels[j] or label, s[: args.min_rank - 1]))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, which="major", color="#e6e5e0", lw=0.6)
    ax.set_xlabel("relative rank  i / n" if args.relative_rank else "rank  i")
    ax.set_ylabel(("centered " if args.centered else "") + "singular value  σᵢ / (n√k)")
    if args.min_rank > 1:  # say on the figure which leading singular values were left out
        if args.min_rank == 2:
            head = "σ₁ not shown (excluded from the fit):"
            rows = [f"{lab}: σ₁ = {h[0]:.3g}" for lab, h in hidden]
        else:
            head = f"σ₁–σ{args.min_rank - 1} not shown:"
            rows = [f"{lab}: σ₁ = {h[0]:.3g}" for lab, h in hidden]
        ax.text(0.98, 0.97, "\n".join([head, *rows]), transform=ax.transAxes, ha="right", va="top",
                fontsize=9, color=MUTED, linespacing=1.4)
    title = args.title or title
    if title:
        ax.set_title(title, fontsize=11, color=INK, loc="left")
    leg_title = None if args.no_fit else "points: spectrum   line: power-law fit"
    ax.legend([h for h, _ in handles], [l for _, l in handles], handler_map={tuple: HandlerTuple(ndivide=None)},
              loc="lower left", frameon=False, fontsize=10, markerscale=2.5, handlelength=3,
              title=leg_title, title_fontsize=9, alignment="left")
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi)
    print(f"wrote {out}")
    if out.suffix == ".png":
        fig.savefig(out.with_suffix(".pdf"))
        print(f"wrote {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()

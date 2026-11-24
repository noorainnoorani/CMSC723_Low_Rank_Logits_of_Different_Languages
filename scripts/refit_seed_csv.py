"""Refit alpha in seed-variability CSVs from their matrices with the current analysis.fit_power_law.

Each row's matrix is found from its tag/matrix column, or from (lang, seed) and --length. The CSV is rewritten in
place with the new alpha (and beta/c when present); the previous alpha is kept in an alpha_legacy column (only on the
first refit, so rerunning is safe). The spectra are saved next to each CSV as <stem>_sv.npz.
"""
import argparse
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
from lrm.arrays import array_exists, array_path, load_array
from lrm.analysis import fit_power_law, normalized_sv
from lrm.config import MATRIX_DIR

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("csv", nargs="+")
ap.add_argument("--length", help="length protocol for CSVs with only lang/seed, e.g. fixed48 or tokens12-48")
ap.add_argument("--model", default="olmo2-1b")
ap.add_argument("--n", type=int, default=300, help="histories = futures per matrix")
ap.add_argument("--workers", type=int, default=16)
args = ap.parse_args()
DIRS = [MATRIX_DIR, MATRIX_DIR / "token_window_seeds"]


def find(name):
    for d in DIRS:
        for cand in (name, name + "_bfloat16"):
            if array_exists(d / f"{cand}.npy"):
                return array_path(d / f"{cand}.npy")
    raise SystemExit(f"Missing matrix for {name}")


def spectrum(path):
    return normalized_sv(load_array(path))


for f in args.csv:
    df = pd.read_csv(f)
    lang = "lang" if "lang" in df else "language"
    if "tag" in df:
        names = df.tag
    elif "matrix" in df:
        names = df.matrix
    else:
        assert args.length, f"{f}: pass --length"
        names = [f"wikipedia_{args.model}_{l}_{args.length}_H{args.n}_F{args.n}_k50_s{int(s)}"
                 for l, s in zip(df[lang], df.seed)]
    paths = [find(n) for n in names]
    with Pool(args.workers) as pool:
        svs = pool.map(spectrum, paths, chunksize=8)
    # Keep the spectra so a later fit change only needs these files (plot_basic_seed_variability.py --sv).
    np.savez_compressed(Path(f).with_name(Path(f).stem + "_sv.npz"), lang=df[lang].to_numpy().astype(str),
                        seed=df.seed.to_numpy().astype(int), sv=np.stack(svs))
    res = [tuple(map(float, fit_power_law(s))) for s in svs]
    if "alpha_legacy" not in df:
        df.insert(df.columns.get_loc("alpha") + 1, "alpha_legacy", df.alpha)
    df["alpha"] = [r[0] for r in res]
    if "beta" in df:
        df["beta"] = [r[1] for r in res]
    if "c" in df:
        df["c"] = [r[2] for r in res]
    df.to_csv(f, index=False)
    d = df.alpha - df.alpha_legacy
    print(f"{f}: {len(df)} rows, alpha change mean {d.mean():+.4f} [{d.min():+.4f}, {d.max():+.4f}]", flush=True)

"""Sampling variability of alpha / effective rank: refit on random half-size submatrices of every run."""
import argparse
import numpy as np
import pandas as pd
from lrm.arrays import load_array
from lrm.analysis import save_subsample_sv, subsample_stats
from lrm.config import CONFIG, MATRIX_DIR, TABLES
from lrm.runs import load_runs

ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--matrices", default=str(MATRIX_DIR))
ap.add_argument("--max-n", type=int, default=300, help="only runs with at most this many histories (the pilot grid)")
ap.add_argument("--models", nargs="+", default=CONFIG["models"] + [CONFIG["untrained"]], help="only these models")
args = ap.parse_args()

sv_dir = MATRIX_DIR.parent / "summary_cache" / "subsample"  # replicate spectra, reused by refit_subsample.py
sv_dir.mkdir(parents=True, exist_ok=True)
rows = []
for meta, npy in load_runs(args.matrices):
    if meta["n_hist"] > args.max_n or meta["model"] not in args.models:
        continue
    stats = subsample_stats(load_array(npy), meta["n_hist"], meta["n_fut"], meta["k"], reps=args.reps, return_sv=True)
    save_subsample_sv(sv_dir / f"{meta['tag']}.npz", stats)
    rows += [dict(tag=meta["tag"], n=meta["n_hist"], n_fut=meta["n_fut"], k=meta["k"],
                  dtype=meta.get("dtype", "float32"), protocol=meta["protocol"], model=meta["model"],
                  lang=meta["lang"], seed=meta["seed"], b=b,
                  **{key: v for key, v in s.items() if key not in ("sv", "sv_centered")})
             for b, s in enumerate(stats)]
df = pd.DataFrame(rows)
df.to_csv(TABLES / "subsample.csv", index=False)
agg = df.groupby(["protocol", "model", "n", "dtype", "lang", "seed"])[["alpha", "alpha_centered", "eff_rank_centered"]]
pd.set_option("display.width", 200)
print(agg.agg(["mean", "std"]).round(3).to_string())

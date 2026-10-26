"""Sampling variability of alpha / effective rank: refit on random half-size submatrices of every run."""
import argparse
import numpy as np
import pandas as pd
from lrm.analysis import subsample_stats
from lrm.config import MATRIX_DIR, TABLES
from lrm.runs import load_runs

ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--matrices", default=str(MATRIX_DIR))
args = ap.parse_args()

rows = []
for meta, npy in load_runs(args.matrices):
    stats = subsample_stats(np.load(npy), meta["n_hist"], meta["n_fut"], meta["k"], reps=args.reps)
    rows += [dict(tag=meta["tag"], n=meta["n_hist"], n_fut=meta["n_fut"], k=meta["k"],
                  dtype=meta.get("dtype", "float32"), protocol=meta["protocol"], model=meta["model"],
                  lang=meta["lang"], seed=meta["seed"], b=b, **s)
             for b, s in enumerate(stats)]
df = pd.DataFrame(rows)
df.to_csv(TABLES / "subsample.csv", index=False)
agg = df.groupby(["protocol", "model", "n", "dtype", "lang", "seed"])[["alpha", "alpha_centered", "eff_rank_centered"]]
pd.set_option("display.width", 200)
print(agg.agg(["mean", "std"]).round(3).to_string())

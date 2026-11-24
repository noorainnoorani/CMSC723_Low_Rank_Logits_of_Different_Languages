"""Recompute results/tables/subsample.csv with the current fit, for the same runs as the existing table.

The existing table covers the fp32 pilot runs (n <= 300). subsample_stats draws its submatrices from
default_rng(0), so with the same reps the replicates are the same submatrices as before; only the fit changes.
Previous values are kept in *_legacy columns.
"""
import argparse
from multiprocessing import Pool
import numpy as np
import pandas as pd
from lrm.arrays import load_array
from lrm.analysis import effective_rank, fit_power_law, fit_power_law_centered, save_subsample_sv, subsample_stats
from lrm.config import MATRIX_DIR
from lrm.config import TABLES
from lrm.runs import load_runs

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--workers", type=int, default=12)
args = ap.parse_args()

path = TABLES / "subsample.csv"
old = pd.read_csv(path)
pilot = {(m["protocol"], m["model"], m["lang"], m["seed"]): (m, npy)
         for m, npy in load_runs() if m["n_hist"] <= 300 and m.get("dtype", "float32") == "float32"}
keys = list(dict.fromkeys(zip(old.protocol, old.model, old.lang, old.seed)))
reps = int(old.b.max()) + 1


SV_DIR = MATRIX_DIR.parent / "summary_cache" / "subsample"  # replicate spectra, one .npz per run


def run(key):
    m, npy = pilot[key]
    path = SV_DIR / f"{m['tag']}.npz"
    if not path.exists():  # first run: SVD the same submatrices once and keep their spectra
        save_subsample_sv(path, subsample_stats(load_array(npy), m["n_hist"], m["n_fut"], m["k"], reps=reps,
                                                return_sv=True))
    z = np.load(path)
    assert len(z["sv"]) == reps
    return key, [dict(alpha=fit_power_law(s)[0], alpha_centered=fit_power_law_centered(sc)[0],
                      eff_rank_centered=effective_rank(sc)) for s, sc in zip(z["sv"], z["sv_centered"])]


SV_DIR.mkdir(parents=True, exist_ok=True)


with Pool(args.workers) as pool:
    new = dict(pool.map(run, keys))
for col in ("alpha", "alpha_centered", "eff_rank_centered"):
    if col + "_legacy" not in old:
        old[col + "_legacy"] = old[col]
    old[col] = [new[(r.protocol, r.model, r.lang, r.seed)][r.b][col] for r in old.itertuples()]
assert np.allclose(old.eff_rank_centered, old.eff_rank_centered_legacy), "submatrices differ from the old table"
old.to_csv(path, index=False)
d = old.alpha - old.alpha_legacy
print(f"{len(old)} rows, alpha change mean {d.mean():+.4f} [{d.min():+.4f}, {d.max():+.4f}]")

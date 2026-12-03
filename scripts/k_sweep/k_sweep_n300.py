"""alpha versus k (top tokens kept per future) for the existing n=300 token-window seed matrices, no inference.

OLMo-2 1B, Wikipedia, tokens 12-48, n=300, k=50, bf16, 23 languages x 100 seeds. Columns of each future are in
descending probability under the future alone, so the first k of its 50 columns are exactly its top-k tokens.
Writes results/k_sweep/token_window_n300_alpha_vs_k.csv (lang, seed, k, alpha) and the spectra (float32) as
token_window_n300_alpha_vs_k_sv.npz. CPU only; run from the repository root with nice.
"""
import os
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from lrm.arrays import array_files, load_array
from lrm.analysis import fit_power_law, normalized_sv  # noqa: E402

KS = [1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50]
D = Path("results/matrices/token_window_seeds")
OUT = Path("results/k_sweep")
PAT = re.compile(r"wikipedia_olmo2-1b_([a-z]+)_tokens12-48_H300_F300_k50_s(\d+)_bfloat16\.np[yz]$")


def sweep(path):
    M = load_array(path)
    assert M.shape == (300, 300 * 50) and np.isfinite(M).all(), path
    M = M.reshape(300, 300, 50)
    return np.stack([normalized_sv(M[:, :, :k].reshape(300, -1)) for k in KS])


if __name__ == "__main__":
    runs = sorted((m.group(1), int(m.group(2)), p) for p in array_files(D, "*_H300_F300_k50_*.npy") if (m := PAT.search(p.name)))
    print(f"{len(runs)} matrices, k = {KS}", flush=True)
    t0 = time.time()
    with Pool(int(os.environ.get("SWEEP_WORKERS", 16))) as pool:
        svs = []
        for i, s in enumerate(pool.imap(sweep, [p for _, _, p in runs], chunksize=4), 1):
            svs.append(s)
            if i % 100 == 0:
                print(f"{i}/{len(runs)} {time.time() - t0:.0f}s", flush=True)
    rows = [dict(lang=l, seed=s, k=k, alpha=float(fit_power_law(sv[j])[0]))
            for (l, s, _), sv in zip(runs, svs) for j, k in enumerate(KS)]
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "token_window_n300_alpha_vs_k.csv", index=False, float_format="%.10f")
    np.savez_compressed(OUT / "token_window_n300_alpha_vs_k_sv.npz", lang=np.array([r[0] for r in runs]),
                        seed=np.array([r[1] for r in runs]), k=np.array(KS), sv=np.stack(svs).astype(np.float32))
    print(df.pivot_table(index="lang", columns="k", values="alpha", aggfunc="mean").round(3).to_string(), flush=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)

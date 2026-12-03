"""alpha for the two n=300 controls of the token-window seeds (seeds 0-9, 23 languages):
OLMo-2 1B with the paper character split (results/matrices/char_seeds/) and Qwen3-0.6B-Base with the 12-48-token window.
Writes results/seed_variability/{char_alpha_10seeds,qwen3-0.6b_token_window_alpha_10seeds}.csv and _sv.npz.
Pass set names as arguments to fit only those sets."""
import re, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from lrm.arrays import array_files, load_array
from lrm.analysis import fit_power_law, normalized_sv  # noqa: E402
SETS = {"char_alpha_10seeds": (Path("results/matrices/char_seeds"),
                               re.compile(r"wikipedia_olmo2-1b_([a-z]+)_chars50-200_H300_F300_k50_s(\d+)_bfloat16\.np[yz]$")),
        "qwen3-0.6b_token_window_alpha_10seeds": (Path("results/matrices/token_window_seeds"),
                               re.compile(r"wikipedia_qwen3-0\.6b_([a-z]+)_tokens12-48_H300_F300_k50_s(\d+)_bfloat16\.np[yz]$"))}
OUT = Path("results/seed_variability")

def sv(path):
    M = load_array(path)
    assert M.shape == (300, 15000) and np.isfinite(M).all(), path
    return normalized_sv(M)

if __name__ == "__main__":
    with Pool(8) as pool:
        for stem, (d, pat) in SETS.items():
            if sys.argv[1:] and stem not in sys.argv[1:]:
                continue
            runs = sorted((m.group(1), int(m.group(2)), p) for p in array_files(d) if (m := pat.search(p.name)))
            svs = pool.map(sv, [p for *_, p in runs], chunksize=4)
            rows = []
            for (l, s, _), x in zip(runs, svs):
                a, b, c = fit_power_law(x)[:3]
                rows.append(dict(lang=l, seed=s, alpha=float(a), beta=float(b), c=float(c)))
            df = pd.DataFrame(rows)
            df.to_csv(OUT / f"{stem}.csv", index=False, float_format="%.10f")
            np.savez_compressed(OUT / f"{stem}_sv.npz", lang=np.array([r[0] for r in runs]),
                                seed=np.array([r[1] for r in runs]), sv=np.stack(svs).astype(np.float32))
            print(stem, len(runs), "runs")
            print(df.groupby("lang").alpha.agg(["count", "mean", "std"]).sort_values("mean").round(4).to_string(), flush=True)

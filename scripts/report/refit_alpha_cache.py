"""Refit alpha in results/summary_cache/*.json with the current analysis.fit_power_law (paper App. A.1.1 fit).

alpha, beta and alpha_centered come from the stored sv / sv_centered; downsized alphas come from the stored
downsized spectra, which are computed from the matrices (and then stored) only when missing. The values written before the refit are kept under "legacy_fit" for before/after comparisons.
Other fields (errors, ranks, eff_rank, ...) do not depend on the fit and are left untouched.
"""
import argparse, json
from pathlib import Path
import numpy as np
from lrm.arrays import load_array
from lrm.analysis import downsized, fit_power_law, fit_power_law_centered, normalized_sv
from lrm.config import MATRIX_DIR

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--cache", default=str(MATRIX_DIR.parent / "summary_cache"))
ap.add_argument("--matrices", default=str(MATRIX_DIR))
args = ap.parse_args()

for c in sorted(Path(args.cache).glob("*.json")):
    d = json.loads(c.read_text())
    if "legacy_fit" not in d:  # first refit: remember the old numbers
        d["legacy_fit"] = dict(alpha=d["alpha"], beta=d["beta"], alpha_centered=d["alpha_centered"],
                               downsized={f: v["alpha"] for f, v in d["downsized"].items()})
    s, sc = np.array(d["sv"]), np.array(d["sv_centered"])
    d["alpha"], d["beta"], _ = map(float, fit_power_law(s))
    d["alpha_centered"] = float(fit_power_law_centered(sc)[0])
    d["fit"] = "paper A.1.1 (drop sigma_1, renumber, keep smallest; centered drops structural zero)"
    M = None
    for f, v in d["downsized"].items():
        if "sv" not in v:
            if M is None:
                meta = json.loads((Path(args.matrices) / c.name).read_text())
                M = load_array(Path(args.matrices) / c.with_suffix(".npy").name, mmap_mode="r")
            sub = np.asarray(downsized(M, meta["n_fut"], meta["k"], int(f)))
            assert list(sub.shape) == v["shape"]
            v["sv"] = normalized_sv(sub).tolist()
        v["alpha"] = float(fit_power_law(np.array(v["sv"]))[0])
    c.write_text(json.dumps(d))
    print(f"{c.stem}: alpha {d['legacy_fit']['alpha']:.4f} -> {d['alpha']:.4f}  "
          f"centered {d['legacy_fit']['alpha_centered']:.4f} -> {d['alpha_centered']:.4f}", flush=True)

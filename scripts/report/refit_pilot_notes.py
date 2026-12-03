"""Recompute the pilot alpha_vs_n / alpha_vs_k entries of results/precision/notes.json with the current fit.

Both come from the bf16 n=300 'char (paper)' OLMo-2 1B matrices (seed 0): alpha_vs_n uses the nested downsized
submatrices (factors 16, 8, 4, 2, 1), alpha_vs_k keeps the first k of the 50 top-token columns of each future.
The legacy fit reproduces the previously stored numbers exactly; those are kept under legacy_alpha_vs_n/_k.
"""
import copy, json
import numpy as np
from lrm.arrays import load_array
from lrm.analysis import downsized, fit_power_law, normalized_sv
from lrm.config import PRECISION_DIR
from lrm.runs import load_runs

path = PRECISION_DIR / "notes.json"
notes = json.loads(path.read_text())
for key in ("alpha_vs_n", "alpha_vs_k"):
    notes.setdefault("legacy_" + key, copy.deepcopy(notes[key]))
runs = {m["lang"]: (m, p) for m, p in load_runs()
        if m["model"] == "olmo2-1b" and m["protocol"] == "char (paper)" and m["seed"] == 0
        and m["n_hist"] == 300 and m.get("dtype", "float32") == "bfloat16"}
for lang in notes["alpha_vs_n"]:
    meta, npy = runs[lang]
    M = load_array(npy)
    nh, nf, k = M.shape[0], meta["n_fut"], meta["k"]
    for f in (16, 8, 4, 2, 1):
        sub = downsized(M, nf, k, f)
        notes["alpha_vs_n"][lang][str(sub.shape[0])] = float(fit_power_law(normalized_sv(sub))[0])
    for kk in notes["alpha_vs_k"][lang]:
        sub = M.reshape(nh, nf, k)[:, :, :int(kk)].reshape(nh, -1)
        notes["alpha_vs_k"][lang][kk] = float(fit_power_law(normalized_sv(sub))[0])
    print(lang, {n: round(a, 4) for n, a in notes["alpha_vs_n"][lang].items()}, flush=True)
path.write_text(json.dumps(notes, indent=1))

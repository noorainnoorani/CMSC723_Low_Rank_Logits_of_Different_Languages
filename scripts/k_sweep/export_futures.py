"""Collect the futures (token ids) and stored top-50 columns of the n=300 token-window seed runs into one file.

Output: logs/futures_n300_tokens12-48.npz with, per run, lang, seed, the futures (ragged, as offsets + flat ids) and
topk [300, 50] for checking that the coverage script selects the same tokens.
"""
import json
import re
from pathlib import Path

import numpy as np

D = Path("results/matrices/token_window_seeds")
PAT = re.compile(r"wikipedia_olmo2-1b_([a-z]+)_tokens12-48_H300_F300_k50_s(\d+)_bfloat16\.json$")
runs = sorted((m.group(1), int(m.group(2)), p) for p in D.glob("*_H300_F300_k50_*.json") if (m := PAT.search(p.name)))
langs, seeds, offsets, flat, topk = [], [], [0], [], []
for lang, seed, p in runs:
    d = json.loads(p.read_text())
    assert len(d["fut_ids"]) == 300 and len(d["topk"]) == 300, p
    for f in d["fut_ids"]:
        flat.extend(f)
        offsets.append(len(flat))
    langs.append(lang); seeds.append(seed); topk.append(d["topk"])
np.savez_compressed("logs/futures_n300_tokens12-48.npz", lang=np.array(langs), seed=np.array(seeds),
                    offsets=np.array(offsets, dtype=np.int64), ids=np.array(flat, dtype=np.int32),
                    topk=np.array(topk, dtype=np.int32))
print(len(runs), "runs,", len(flat), "future tokens")

"""Probability covered by the top-k next tokens of each future, for the n=300 token-window seed runs (OLMo-2 1B, bf16).

Uses the same context as the matrix's column selection (lm.prefix + future, lrm.matrix.future_topk). For every future:
coverage(k) = sum of the k largest next-token probabilities, k in KS, and the entropy (nats) of the full distribution.
Also reports how often the recomputed top-50 equals the stored columns (bf16 near-ties can swap order).

  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u scripts/k_sweep/topk_coverage.py   # after scripts/k_sweep/export_futures.py
Writes results/k_sweep/topk_coverage_n300.npz and topk_coverage_n300.csv (per-run means).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "src")
from lrm.matrix import _length_batches  # noqa: E402
from lrm.model import LM  # noqa: E402

KS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
OUT = Path("results/k_sweep")
OUT.mkdir(parents=True, exist_ok=True)
z = np.load("logs/futures_n300_tokens12-48.npz")
offsets, ids = z["offsets"], z["ids"]
torch.backends.cuda.matmul.allow_tf32 = False
lm = LM("olmo2-1b", dtype=torch.bfloat16)
n_runs = len(z["lang"])
cov = np.zeros((n_runs, 300, len(KS)), np.float32)
ent = np.zeros((n_runs, 300), np.float32)
same_set = np.zeros(n_runs, np.float32)
same_order = np.zeros(n_runs, np.float32)
kidx = torch.tensor([k - 1 for k in KS], device=lm.device)
t0 = time.time()
with torch.no_grad():
    for r in range(n_runs):
        futs = [ids[offsets[300 * r + i]:offsets[300 * r + i + 1]].tolist() for i in range(300)]
        seqs = [lm.prefix + f for f in futs]
        top50 = np.zeros((300, 50), np.int64)
        for b in _length_batches([len(s) for s in seqs], 8192, 64):
            logp = torch.log_softmax(lm.centered_logits([seqs[i] for i in b]).float(), dim=-1)
            p = logp.exp()
            top = p.topk(max(KS), dim=-1)
            cov[r, b] = top.values.cumsum(-1)[:, kidx].cpu().numpy()
            ent[r, b] = (-(p * logp).sum(-1)).cpu().numpy()
            top50[b] = top.indices[:, :50].cpu().numpy()
        stored = z["topk"][r]
        same_order[r] = (top50 == stored).all(1).mean()
        same_set[r] = np.mean([set(a) == set(s) for a, s in zip(top50.tolist(), stored.tolist())])
        if (r + 1) % 100 == 0:
            print(f"{r + 1}/{n_runs} {time.time() - t0:.0f}s top50 same set {same_set[:r + 1].mean():.4f}", flush=True)
np.savez_compressed(OUT / "topk_coverage_n300.npz", lang=z["lang"], seed=z["seed"], k=np.array(KS),
                    coverage=cov, entropy=ent, top50_same_set=same_set, top50_same_order=same_order)
df = pd.DataFrame({"lang": z["lang"], "seed": z["seed"], "entropy": ent.mean(1),
                   "top50_same_set": same_set, "top50_same_order": same_order,
                   **{f"cov{k}": cov[:, :, j].mean(1) for j, k in enumerate(KS)}})
df.to_csv(OUT / "topk_coverage_n300.csv", index=False, float_format="%.6f")
print(df.groupby("lang")[["cov10", "cov50", "cov500", "entropy"]].mean().sort_values("cov50").round(3).to_string())
print(f"top-50 same set: {same_set.mean():.4f}; same order: {same_order.mean():.4f}; done in {time.time() - t0:.0f} s", flush=True)

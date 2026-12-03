"""Character-protocol control for the 300-seed experiment: OLMo-2 1B, paper split (200-char window cut at
l ~ U[50, 200]), n=300, k=50, bf16, sampling seeds 0-9.

Articles follow the same rule as scripts/seed_variability.py: the prepared pool when it exists, otherwise the
local parquet shuffled with the seed (buffer 10,000). Matrices go to results/matrices/char_seeds/.
Workers claim runs with a flock on <tag>.lock, so several GPUs can share the list.

  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u scripts/char_seeds.py --langs en sw ... --seeds 0 1 ... 9
"""
import argparse
import fcntl
import sys

import torch
from datasets import load_dataset

sys.path.insert(0, "src")
import lrm.data as data  # noqa: E402
from lrm.arrays import array_exists, remove_array
from lrm.config import DATA_DIR, MATRIX_DIR  # noqa: E402
from lrm.experiments import build, settings  # noqa: E402
from lrm.model import LM  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", default="olmo2-1b")
ap.add_argument("--langs", nargs="+", required=True)
ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
a = ap.parse_args()
OUT = MATRIX_DIR / "char_seeds"
OUT.mkdir(parents=True, exist_ok=True)
pooled = data.iter_wikipedia


def iter_wikipedia(lang, seed=0):
    """Pool if present, else the local parquet shuffle used by seed_variability.py (never the network stream)."""
    if data.wikipedia_pool_path(lang, seed).exists():
        yield from pooled(lang, seed)
        return
    files = sorted(str(p) for p in (DATA_DIR / "wikipedia_full" / f"20231101.{lang}").glob("*.parquet"))
    assert files, f"Local Wikipedia files missing: {lang}"
    ds = load_dataset("parquet", data_files=files, split="train", streaming=True)
    for row in ds.shuffle(seed=seed, buffer_size=10000):
        yield row["text"]


data.iter_wikipedia = iter_wikipedia  # wikipedia_histories_futures looks this name up at call time
kw = dict(n_hist=300, n_fut=300, k=50, l_min=50, l_max=200, units="chars", dtype="bfloat16")
lm = None
for seed in a.seeds:
    for lang in a.langs:
        _, tag = settings(a.model, lang, seed=seed, out=OUT, **kw)
        if (OUT / f"{tag}.json").exists() and array_exists(OUT / f"{tag}.npy"):
            continue
        claim = open(OUT / f"{tag}.lock", "w")
        try:
            fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            claim.close()
            continue
        if not ((OUT / f"{tag}.json").exists() and array_exists(OUT / f"{tag}.npy")):
            print("start", tag, flush=True)
            lm = lm or LM(a.model, dtype=torch.bfloat16)
            remove_array(OUT / f"{tag}.npz")  # Drop either format when completion metadata is missing.
            build(a.model, lang, lm=lm, out=OUT, seed=seed, **kw)
        claim.close()
print("no unclaimed runs left", flush=True)

"""Scale-up runs (n = configs/experiments.yaml `scale.n`, bf16) shared by several GPU workers.

Runs are listed in priority order (cheap, most informative protocols first). Each worker claims the
next unclaimed run with an exclusive lock file, so start one worker per GPU:

  CUDA_VISIBLE_DEVICES=0 uv run python scripts/run_scale.py --worker 0
  CUDA_VISIBLE_DEVICES=1 uv run python scripts/run_scale.py --worker 1
  uv run python scripts/run_scale.py --list               # the queue and what is done / claimed

Finished runs are skipped. On CUDA OOM the worker waits --oom-wait seconds and retries the run (other
jobs on a shared GPU may free memory). A run that fails otherwise keeps its lock (logs/locks/<tag>.lock)
and is not retried until the lock is deleted. A worker stopped by SIGTERM or Ctrl-C releases its run.
"""
import argparse
import os
import signal
import sys
import time
import traceback
from pathlib import Path

import torch

from lrm.arrays import array_exists, remove_array
from lrm.config import CONFIG, MATRIX_DIR, ROOT
from lrm.experiments import build, settings
from lrm.model import LM

LOCKS = ROOT / "logs" / "locks"

# Keep the memory PyTorch has cached instead of handing it back to the driver between runs: on a
# shared GPU another process can take it in the meantime and the next run would fail with OOM.
torch.cuda.empty_cache = lambda: None


def scale_runs():
    """Keyword arguments of `build` for every scale-up run, in priority order: the large models at the
    pilot n, then the base models at n = scale.n with the slow char-protocol runs last, and finally the
    large models at n = scale.n (token window only; their char runs at this n would take days)."""
    c, s = CONFIG, CONFIG["scale"]
    common = dict(n_hist=s["n"], n_fut=s["n"], k=c["k"], dtype=s["dtype"])
    pilot = dict(n_hist=c["n"], n_fut=c["n"], k=c["k"], dtype=s["dtype"])
    polymath = dict(source="polymath", n_hist=c["n_polymath"], n_fut=c["n_polymath"], k=c["k"], dtype=s["dtype"])
    window = dict(units="tokens", l_min=c["token_window"][0], l_max=c["token_window"][1])
    wiki, ref = c["wikipedia_langs"], c["token_match_reference"]
    return ([r for m in c["large_models"] for r in
             [dict(model=m, lang=l, **pilot, **window) for l in wiki]
             + [dict(model=m, lang=l, **pilot) for l in wiki]
             + [dict(model=m, lang=l, **polymath) for l in c["polymath_langs"]]]
            + [dict(model=m, lang=l, **common, **window) for m in c["models"] for l in wiki]
            + [dict(model=m, lang=l, match_tokens_to=ref, **common) for m in c["models"] for l in wiki if l != ref]
            + [dict(model=c["untrained"], lang=l, **common, **window) for l in wiki]
            + [dict(model=m, lang=l, **common) for m in c["models"] for l in wiki]
            + [dict(model=c["untrained"], lang=l, **common) for l in wiki]
            + [dict(model=m, lang=l, **common, **window) for m in c["large_models"] for l in wiki])


def claim(tag):
    LOCKS.mkdir(parents=True, exist_ok=True)
    try:
        os.close(os.open(LOCKS / f"{tag}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--worker", default="0", help="name used in log lines")
ap.add_argument("--list", action="store_true", help="print the queue and exit")
ap.add_argument("--chunk-tokens", type=int, default=6000)
ap.add_argument("--max-chunk", type=int, default=64)
ap.add_argument("--compile", action="store_true", help="torch.compile the model (~1.5x faster, same alpha; "
                "needs a Python with headers, e.g. uv sync --managed-python)")
ap.add_argument("--oom-wait", type=int, default=600, help="seconds to wait before retrying a run after CUDA OOM")
ap.add_argument("--out", default=str(MATRIX_DIR))
a = ap.parse_args()
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so that `kill` releases the current run

out = Path(a.out)
lm = None
for r in scale_runs():
    tag = settings(**r, out=out)[1]
    done, locked = array_exists(out / f"{tag}.npy"), (LOCKS / f"{tag}.lock").exists()
    if a.list:
        print(f"{'done' if done else 'claimed' if locked else 'todo':8s} {tag}")
        continue
    if done or not claim(tag):
        continue
    print(f"[worker {a.worker}] start {tag}", flush=True)
    try:
        while True:
            try:
                if lm is None or lm.name != r["model"]:
                    lm = None
                    lm = LM(r["model"], dtype=getattr(torch, r["dtype"]))
                    if a.compile:
                        lm.base = torch.compile(lm.base, dynamic=True)
                build(lm=lm, chunk_tokens=a.chunk_tokens, max_chunk=a.max_chunk, out=out, **r)
                break
            except torch.cuda.OutOfMemoryError:
                traceback.print_exc()
                print(f"[worker {a.worker}] OOM {tag}; retrying in {a.oom_wait}s", flush=True)
                time.sleep(a.oom_wait)
    except Exception:
        traceback.print_exc()
        print(f"[worker {a.worker}] FAILED {tag} (lock kept)", flush=True)
    except BaseException:  # stopped: drop a half-written matrix and release the run
        if not (out / f"{tag}.json").exists():
            remove_array(out / f"{tag}.npy")
            (LOCKS / f"{tag}.lock").unlink(missing_ok=True)
        print(f"[worker {a.worker}] stopped, released {tag}", flush=True)
        raise

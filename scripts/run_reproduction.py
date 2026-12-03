"""Reproduction of Golowich et al. (2025): L_{M,50}(H, F) with |H| = |F| = 10^4 (wiki, olmo-mix-1124).

Each model's matrix is split into row blocks; any number of workers (one per GPU) claim blocks through
file locks, checkpoint every 30 min (in a background thread), and resume after a restart. The worker that finds a model's last
block finished runs its analysis (spectra, alpha, low-rank KL). Start with scripts/start_reproduction.sh.

    python scripts/run_reproduction.py --worker gpu1             # GPU worker
    python scripts/run_reproduction.py --prepare-only            # sample H and F on the CPU
"""
import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone

import numpy as np
import torch

from lrm import reproduction as R
from lrm.arrays import load_array, save_array
from lrm.checkpoint import MatrixCheckpoint, atomic_json
from lrm.matrix import _length_batches
from lrm.model import LM

ORDER = ["olmo1b", "olmo1b-ckpt0", "llama1b", "gemma1b", "mamba1.4b", "olmo7b"]


def log(message):
    print(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {message}", flush=True)


@contextmanager
def locked(path, block=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | (0 if block else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        yield True


def prepare_samples(args):
    path = R.OUT / "samples.json"
    with locked(R.OUT / "samples.lock"):
        if not path.exists():
            log(f"sample H, F: n={args.n} from {R.WIKI_REPO} wiki")
            hist, fut, stats = R.paper_histories_futures(args.n, seed=args.seed)
            atomic_json(path, dict(config=dict(n=args.n, l_min=50, l_max=200, seed=args.seed, source=R.WIKI_REPO,
                                               files=R.WIKI_FILES), stats=stats, histories=hist, futures=fut))
            log(f"sampled {len(hist)} histories, {len(fut)} futures ({stats['zero_length_futures']} empty futures dropped)")
    samples = json.loads(path.read_text())
    if samples["config"]["n"] != args.n or samples["config"]["seed"] != args.seed:
        raise ValueError("Existing samples have different n/seed; use a separate LRM_REPRO_OUT")
    return samples


def available(model):
    """Mamba needs the Hub CUDA kernels (a `kernels` version transformers accepts); without them it is ~20x
    too slow. Checked in a subprocess so a package installed while the worker runs is seen correctly."""
    if not model.startswith("mamba"):
        return True
    check = "from transformers.utils.import_utils import is_kernels_available as f; raise SystemExit(not f())"
    return subprocess.run([sys.executable, "-c", check], capture_output=True).returncode == 0


def load(model, args, samples):
    repo, revision = R.MODELS[model]
    commit = R.MODEL_COMMITS[model]
    samples_sha256 = hashlib.sha256((R.OUT / "samples.json").read_bytes()).hexdigest()
    dtype, autocast_dtype = {"bf16": (torch.bfloat16, None), "fp32": (torch.float32, None),
                            "fp32-fp16": (torch.float32, torch.float16)}[args.precision]
    if autocast_dtype is not None and not model.startswith("mamba"):
        raise ValueError("fp32-fp16 precision has only been validated for Mamba")
    d = R.model_dir(model)
    if (d / "run.json").exists():
        meta = json.loads((d / "run.json").read_text())
        if meta.get("precision", "bf16") != args.precision:
            raise ValueError(f"Cannot resume {model} with different precision: {args.precision}")
        expected = dict(repo=repo, commit=commit, samples_sha256=samples_sha256,
                        k=args.k, block_rows=args.block_rows)
        if any(meta[key] != value for key, value in expected.items()):
            raise ValueError(f"Cannot resume {model} with different inputs; use a separate LRM_REPRO_OUT")
    log(f"load {model}: {repo}@{commit} {args.precision} on {torch.cuda.get_device_name(0)}")
    lm = LM(f"{repo}@{commit}", dtype=dtype, prefix="default",
            autocast_dtype=autocast_dtype,
            tokenizer_revision=R.MODEL_COMMITS["olmo1b"] if model == "olmo1b-ckpt0" else commit)
    lm.hist = [lm.encode(h) for h in samples["histories"]]
    lm.fut = [lm.encode(f) for f in samples["futures"]]
    with locked(d / "prepare.lock"):
        if not (d / "run.json").exists():
            topk, vals = [None] * len(lm.fut), [None] * len(lm.fut)
            seqs = [lm.prefix + f for f in lm.fut]
            for b in _length_batches([len(s) for s in seqs], 8192, 64):
                L = lm.centered_logits([seqs[i] for i in b])
                v, ix = L.topk(args.k, dim=-1)  # descending probability
                for row, i in enumerate(b):
                    topk[i], vals[i] = ix[row].cpu().numpy(), v[row].cpu().numpy()
            save_array(d / "topk.npy", np.stack(topk))
            save_array(d / "topk_vals.npy", np.stack(vals).astype(np.float32))
            atomic_json(d / "run.json", dict(
                model=model, repo=repo, revision=revision, commit=commit,
                dtype=str(dtype).removeprefix("torch."), precision=args.precision,
                autocast_dtype=str(autocast_dtype).removeprefix("torch.") if autocast_dtype else None,
                hub_kernel_version=4 if lm.recurrent else None,
                prefix=lm.prefix, prefix_text=[lm.tok.decode([t]) for t in lm.prefix],
                n_hist=len(lm.hist), n_fut=len(lm.fut), k=args.k, block_rows=args.block_rows,
                samples_sha256=samples_sha256,
                hist_tokens=[len(h) for h in lm.hist], fut_tokens=[len(f) for f in lm.fut],
                created_at=datetime.now(timezone.utc).isoformat()))
    meta = json.loads((d / "run.json").read_text())
    lm.topk = torch.from_numpy(load_array(d / "topk.npy")).to(lm.device)
    signature_meta = {k: meta[k] for k in ("repo", "revision", "commit", "samples_sha256", "k")}
    if args.precision != "bf16":  # Keep signatures of existing HPC runs unchanged.
        signature_meta["precision"] = args.precision
    lm.signature = hashlib.sha256(json.dumps(signature_meta,
                                             sort_keys=True).encode() + load_array(d / "topk.npy").tobytes()).hexdigest()
    lm.meta = meta
    return lm


class BackgroundCheckpoint(MatrixCheckpoint):
    """MatrixCheckpoint whose periodic commits (msync + fsync + progress.json) run in a thread, so the GPU
    keeps computing. A commit claims only the rows filled when it started; forced saves are synchronous."""

    def save(self, force=False):
        worker = getattr(self, "_worker", None)
        if force:
            if worker is not None:
                worker.join()
            return super().save(force=True)
        if not self.dirty or (worker is not None and worker.is_alive()) or time.monotonic() - self.last_save < self.interval:
            return False
        filled, self.dirty, self.last_save = self.filled.copy(), False, time.monotonic()
        self._worker = threading.Thread(target=self._commit, args=(filled,), daemon=True)
        self._worker.start()
        return True

    def _commit(self, filled):
        self.matrix.flush()
        with self.path.open("rb") as f:
            os.fsync(f.fileno())
        atomic_json(self.progress_path, dict(
            version=1, shape=list(self.shape), signature=self.signature, done_futures=filled.tolist(),
            pairs=int(filled.sum()), active_seconds=self.previous_seconds + time.monotonic() - self.started,
            updated_at=datetime.now(timezone.utc).isoformat()))
        log(f"checkpoint {self.directory.name}: {int((filled > 0).sum())} rows on disk")


def fill_block(lm, a, b, args, stop):
    d = R.model_dir(lm.meta["model"]) / "blocks" / f"rows{a:05d}-{b:05d}"
    nF, k = lm.meta["n_fut"], lm.meta["k"]
    ck = BackgroundCheckpoint(d, (b - a, nF, k), lm.signature, args.checkpoint_seconds)
    started, rows_done = time.monotonic(), 0
    row = torch.empty((nF, k), dtype=torch.float32, device=lm.device)
    try:
        for r in range(b - a):
            if ck.filled[r] >= nF:
                continue
            if stop[0]:
                return False
            h = lm.prefix + lm.hist[a + r]
            # One device-to-host copy per row, so the GPU queue never waits on a per-batch copy.
            for batch in _length_batches([len(h) + len(f) for f in lm.fut], args.chunk_tokens, args.max_chunk):
                if stop[0]:
                    return False  # the unfinished row is recomputed on restart
                idx = torch.as_tensor(batch, device=lm.device)
                L = lm.centered_logits_shared_prefix(h, [lm.fut[j] for j in batch])
                row[idx] = L.gather(1, lm.topk[idx])
            ck.write_row(r, 0, row.cpu().numpy())
            rows_done += 1
            if rows_done == 1 or rows_done % 10 == 0:
                rate = rows_done / (time.monotonic() - started)
                log(f"{lm.meta['model']} rows {a}-{b}: {r + 1}/{b - a} ({rate * 3600:.0f} rows/h)")
        ck.save(force=True)
        atomic_json(d / "done.json", dict(rows=[a, b], signature=lm.signature,
                                          finished_at=datetime.now(timezone.utc).isoformat()))
        return True
    finally:
        ck.close()


def block_done(model, a, b):
    return (R.model_dir(model) / "blocks" / f"rows{a:05d}-{b:05d}" / "done.json").exists()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", default="cpu")
    ap.add_argument("--models", nargs="+", default=ORDER, choices=list(R.MODELS))
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block-rows", type=int, default=250)
    ap.add_argument("--chunk-tokens", type=int, default=12000)
    ap.add_argument("--max-chunk", type=int, default=256)
    ap.add_argument("--precision", choices=["bf16", "fp32", "fp32-fp16"], default="bf16")
    ap.add_argument("--checkpoint-seconds", type=float, default=1800)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    R.OUT.mkdir(parents=True, exist_ok=True)
    samples = prepare_samples(args)
    if args.prepare_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    stop = [False]

    def request_stop(signum, frame):
        stop[0] = True
        log(f"signal {signum}: checkpoint and stop")
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGHUP, request_stop)  # e.g. the tmux server going away
    lm = None
    n_hist = len(samples["histories"])
    while not stop[0]:
        did, pending = False, False
        # Prefer the loaded model, then the configured order.
        order = sorted(args.models, key=lambda m: (lm is None or m != lm.meta["model"], args.models.index(m)))
        for model in order:
            if (R.model_dir(model) / "analysis.json").exists():
                continue
            pending = True
            if not available(model):
                continue
            blocks = R.block_ranges(n_hist, args.block_rows)
            todo = [(a, b) for a, b in blocks if not block_done(model, a, b)]
            if not todo:
                with locked(R.model_dir(model) / "analysis.lock", block=False) as got:
                    if got and not (R.model_dir(model) / "analysis.json").exists():
                        if lm is not None:
                            del lm
                            lm = None
                            torch.cuda.empty_cache()
                        log(f"analyze {model}")
                        res = R.analyze(model)
                        log(f"result {model}: alpha={res['sizes']['1']['alpha']:.4f} (paper {res['paper_alpha']})")
                        did = True
                        break
                continue
            for a, b in todo:
                with locked(R.model_dir(model) / "blocks" / f"rows{a:05d}-{b:05d}.lock", block=False) as got:
                    if not got or block_done(model, a, b):
                        continue
                    if lm is None or lm.meta["model"] != model:
                        lm = None
                        torch.cuda.empty_cache()
                        lm = load(model, args, samples)
                    atomic_json(R.model_dir(model) / "blocks" / f"rows{a:05d}-{b:05d}.owner.json",
                                dict(worker=args.worker, pid=os.getpid(), started=datetime.now(timezone.utc).isoformat()))
                    log(f"worker={args.worker} {model} rows {a}-{b}")
                    if not fill_block(lm, a, b, args, stop):
                        log("stopped; rerun to resume")
                        return
                    did = True
                    break
            if did:
                break
        if not pending:
            log("all models finished")
            return
        if not did:
            if lm is not None:  # nothing to claim: give the GPU memory back while waiting
                lm = None
                torch.cuda.empty_cache()
            time.sleep(60)


if __name__ == "__main__":
    main()

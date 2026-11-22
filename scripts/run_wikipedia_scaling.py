"""One Wikipedia 10K draw for one language (--lang, default en), with dynamically shared inference row blocks.

Each (history, future) pair is computed once. Larger stages extend the same
blocks; fine size milestones only read leading submatrices for full spectra.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import torch

from lrm.checkpoint import MatrixCheckpoint, atomic_json, spectral_summary
from lrm.config import DATA_DIR, ROOT
from lrm.matrix import _length_batches, future_topk
from lrm.model import LM, MODELS
from run_checkpointed_scale import prepare_manifest

SIZES = sorted(set(np.rint(np.geomspace(10, 10000, 25)).astype(int).tolist()
                   + [300, 2000, 2500, 5000]))


def log(message):
    print(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {message}", flush=True)


@contextmanager
def locked(path, blocking=False):
    with path.open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        yield True


def ranges(n, block_rows):
    return [(a, min(a + block_rows, n)) for a in range(0, n, block_rows)]


def block_dir(out, a, b):
    return out / "blocks" / f"rows{a:05d}-{b:05d}"


def stage_blocks(out, n, maximum, block_rows):
    return [(a, b, block_dir(out, a, b)) for a, b in ranges(maximum, block_rows) if a < n]


def stage_complete(out, n, maximum, block_rows):
    return all((d / f"n{n}.done.json").exists() for _, _, d in stage_blocks(out, n, maximum, block_rows))


def prepare(args):
    args.out.mkdir(parents=True, exist_ok=True)
    with locked(args.out / "prepare.lock", blocking=True):
        manifest = prepare_manifest(args, args.lang, args.out)
        identity = json.loads((args.model_path / "model_verified.json").read_text())
        if identity["repo"] != MODELS[args.model]:
            raise ValueError("Local model does not match requested checkpoint")
        pool = Path(manifest["pool"])
        if not pool.exists():  # samples prepared on another machine: same file in this checkout (hash checked below)
            pool = DATA_DIR / "wikipedia_scale" / pool.name
        pool_digest = hashlib.sha256()
        with pool.open("rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                pool_digest.update(chunk)
        pool_hash = pool_digest.hexdigest()
        config = dict(model=args.model, model_identity=identity, lang=args.lang, n_hist=args.max_n,
                      n_fut=args.max_n, k=args.k, seed=args.seed, dtype="bfloat16",
                      units="tokens", l_min=12, l_max=48, prefix="separator",
                      source="wikimedia/wikipedia", dataset_config=f"20231101.{args.lang}",
                      pool_sha256=pool_hash, samples_sha256=hashlib.sha256(
                          (args.out / "samples.json").read_bytes()).hexdigest(),
                      block_rows=args.block_rows, stages=args.stages, sizes=args.sizes,
                      chunk_tokens=args.chunk_tokens, max_chunk=args.max_chunk)
        path = args.out / "config.json"
        if path.exists() and json.loads(path.read_text()) != config:
            raise ValueError("Existing configuration differs; use a separate --out")
        atomic_json(path, config)
        for a, b in ranges(args.max_n, args.block_rows):
            block_dir(args.out, a, b).mkdir(parents=True, exist_ok=True)
    return manifest, config


def fill_block(args, lm, manifest, topk, signature, a, b, target, stop):
    directory = block_dir(args.out, a, b)
    ck = MatrixCheckpoint(directory, (b - a, args.max_n, args.k), signature, args.checkpoint_seconds)
    started, pairs_before = time.monotonic(), ck.pairs
    hist, fut = manifest["hist_ids"], manifest["fut_ids"]
    row = torch.empty((target, args.k), dtype=torch.float32, device=lm.device)
    try:
        for hi in range(a, min(b, target)):
            start = int(ck.filled[hi - a])
            if start >= target:
                continue
            if stop[0]:
                return None
            lengths = [len(lm.prefix) + len(hist[hi]) + len(f) for f in fut[start:target]]
            for batch in _length_batches(lengths, args.chunk_tokens, args.max_chunk):
                if stop[0]:
                    return None
                fi = [start + int(i) for i in batch]
                logits = lm.centered_logits_shared_prefix(lm.prefix + hist[hi], [fut[j] for j in fi])
                ix = torch.as_tensor(fi, device=lm.device)
                row[ix] = logits.gather(1, topk[ix])
            ck.write_row(hi - a, start, row[start:target].cpu().numpy())
        ck.save(force=True)
        record = dict(worker=args.worker, rows=[a, min(b, target)], target=target,
                      signature=signature, pairs=ck.pairs - pairs_before,
                      seconds=time.monotonic() - started,
                      finished_at=datetime.now(timezone.utc).isoformat())
        atomic_json(directory / f"n{target}.done.json", record)
        return record
    finally:
        ck.save(force=True)


class LeadingMatrix:
    """Read-only leading view across the inference blocks, without snapshot copies."""
    def __init__(self, out, n, maximum, block_rows, k):
        self.shape = (n, n * k)
        self.parts = []
        for a, b, directory in stage_blocks(out, n, maximum, block_rows):
            state = json.loads((directory / "progress.json").read_text())
            if min(state["done_futures"][:min(b, n) - a]) < n:
                raise ValueError("Requested submatrix has incomplete rows")
            matrix = np.load(directory / "matrix.partial.npy", mmap_mode="r")
            self.parts.append(matrix[:min(b, n) - a, :n * k])

    def __getitem__(self, index):
        rows, cols = index
        if rows != slice(None):
            raise ValueError("LeadingMatrix expects all history rows")
        return np.concatenate([part[:, cols] for part in self.parts])


def analyze_ready(args, maximum_completed, signature, stop, device="cuda"):
    for n in sorted((v for v in args.sizes if v <= maximum_completed), reverse=True):
        path = args.out / f"n{n}.spectrum.json"
        if path.exists() or stop[0]:
            continue
        with locked(args.out / f"n{n}.analysis.lock") as acquired:
            if not acquired or path.exists():
                continue
            log(f"analyze n={n}: leading {n} x {n * args.k} Wikipedia matrix")
            matrix = LeadingMatrix(args.out, n, args.max_n, args.block_rows, args.k)
            summary = spectral_summary(matrix, device=device)
            atomic_json(path, dict(**summary, n_hist=n, n_fut=n, k=args.k,
                                  input_signature=signature, worker=args.worker,
                                  source="wikimedia/wikipedia", dataset_config=f"20231101.{args.lang}"))
            log(f"alpha n={n}: raw={summary['alpha']:.6f} centered={summary['alpha_centered']:.6f}")


def run(args, manifest, config):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    stop = [False]
    def request_stop(signum, frame):
        stop[0] = True
        log(f"signal {signum}: save and stop after current batch")
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, request_stop)
    with locked(args.out / f"worker-{args.worker}.lock") as acquired:
        if not acquired:
            raise RuntimeError(f"Worker {args.worker} is already active")
        log(f"load {args.model} on {torch.cuda.get_device_name(0)}")
        lm = LM(args.model, dtype=torch.bfloat16, model_path=args.model_path)
        with locked(args.out / "topk.lock", blocking=True):
            path = args.out / "topk.npy"
            if not path.exists():
                topk = future_topk(lm, manifest["fut_ids"], args.k).numpy()
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.save(f, topk)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, path)
        topk_array = np.load(path)
        signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode() + topk_array.tobytes()).hexdigest()
        topk = torch.as_tensor(topk_array, device=lm.device)
        ledger = dict(worker=args.worker, pid=os.getpid(), pairs=0, seconds=0., blocks=0,
                      started_at=datetime.now(timezone.utc).isoformat())
        ledger_path = args.out / f"worker-{args.worker}.json"
        while not stop[0]:
            target = next((n for n in args.stages if not stage_complete(
                args.out, n, args.max_n, args.block_rows)), None)
            if target is None:
                del lm
                torch.cuda.empty_cache()
                analyze_ready(args, args.max_n, signature, stop)
                if stop[0]:
                    return
                if all((args.out / f"n{n}.spectrum.json").exists() for n in args.sizes):
                    atomic_json(args.out / "done.json", dict(signature=signature,
                        finished_at=datetime.now(timezone.utc).isoformat()))
                    with locked(args.out / "plot.lock") as acquired:
                        if acquired and not (args.out / "plotted.json").exists():
                            subprocess.run([sys.executable, str(ROOT / "scripts/report/plot_wikipedia_scaling.py"),
                                            "--out", str(args.out)], check=True)
                            atomic_json(args.out / "plotted.json", dict(done=True))
                else:
                    time.sleep(2)
                    # No more inference is needed; wait for other spectrum workers.
                    while not stop[0] and not all((args.out / f"n{n}.spectrum.json").exists() for n in args.sizes):
                        time.sleep(2)
                    if not stop[0]:
                        atomic_json(args.out / "done.json", dict(signature=signature,
                            finished_at=datetime.now(timezone.utc).isoformat()))
                log("all inference complete; spectra finished or claimed by other workers")
                return
            # New rows cost target pairs; existing rows cost only their missing futures.
            tasks = []
            for a, b, directory in stage_blocks(args.out, target, args.max_n, args.block_rows):
                if (directory / f"n{target}.done.json").exists():
                    continue
                p = directory / "progress.json"
                saved = json.loads(p.read_text())["done_futures"] if p.exists() else [0] * (b - a)
                cost = sum(max(0, target - f) for f in saved[:min(b, target) - a])
                tasks.append((cost, a, b, directory))
            worked = False
            for cost, a, b, directory in sorted(tasks, reverse=True):
                with locked(directory / "worker.lock") as acquired:
                    if not acquired or (directory / f"n{target}.done.json").exists():
                        continue
                    log(f"claim n={target} rows={a}:{min(b, target)} estimated_pairs={cost}")
                    record = fill_block(args, lm, manifest, topk, signature, a, b, target, stop)
                    if record is None:
                        return
                    ledger["pairs"] += record["pairs"]
                    ledger["seconds"] += record["seconds"]
                    ledger["blocks"] += 1
                    ledger["last_target"] = target
                    ledger["updated_at"] = record["finished_at"]
                    atomic_json(ledger_path, ledger)
                    rate = record["pairs"] / max(record["seconds"], 1e-6)
                    log(f"saved n={target} rows={a}:{min(b, target)} {rate:.0f} pairs/s")
                    worked = True
                    break
            if not worked:
                completed = max([0] + [n for n in args.stages if stage_complete(
                    args.out, n, args.max_n, args.block_rows)])
                analyze_ready(args, completed, signature, stop)
                time.sleep(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", default="prepare")
    ap.add_argument("--model", default="olmo2-1b", choices=["olmo2-1b"])
    ap.add_argument("--model-path", required=True, type=Path)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--out", type=Path, help="default: results/wikipedia_scaling/olmo2-1b/<lang>")
    ap.add_argument("--max-n", type=int, default=10000)
    ap.add_argument("--stages", type=int, nargs="+", default=[300, 1000, 2000, 5000, 10000])
    ap.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    ap.add_argument("--block-rows", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--pool-articles", type=int, default=32000)
    ap.add_argument("--checkpoint-seconds", type=float, default=30)
    ap.add_argument("--chunk-tokens", type=int, default=12000)
    ap.add_argument("--max-chunk", type=int, default=256)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--analyze-only", action="store_true", help="analyze complete stages without loading the model")
    ap.add_argument("--analysis-device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()
    args.out = args.out or ROOT / "results/wikipedia_scaling/olmo2-1b" / args.lang
    args.stages = sorted(set(args.stages + [args.max_n]))
    args.sizes = sorted(set(args.sizes + args.stages))
    if min(args.sizes) < 5 or max(args.sizes) > args.max_n or args.block_rows < 1 or args.checkpoint_seconds <= 0:
        ap.error("Sizes must lie in [5,max_n]; block rows and checkpoint interval must be positive")
    manifest, config = prepare(args)
    log(f"prepared {len(manifest['hist_ids'])} H and {len(manifest['fut_ids'])} F from 20231101.{args.lang}")
    if args.analyze_only:
        torch.set_num_threads(4)
        completed = max([0] + [n for n in args.stages if stage_complete(
            args.out, n, args.max_n, args.block_rows)])
        signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()
                                   + np.load(args.out / "topk.npy").tobytes()).hexdigest()
        analyze_ready(args, completed, signature, [False], device=args.analysis_device)
        subprocess.run([sys.executable, str(ROOT / "scripts/report/plot_wikipedia_scaling.py"),
                        "--out", str(args.out)], check=True)
    elif not args.prepare_only:
        run(args, manifest, config)


if __name__ == "__main__":
    main()

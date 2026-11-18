"""Nested matrix-size experiments, with durable 30-second checkpoints.

Run with scripts/start_scale_tmux.sh from a GPU-enabled SSH terminal. Re-running
the same command resumes from progress.json. Default: English through n=5000,
with fixed samples/storage reserved through n=10000 for a possible later extension.
"""
import argparse
import fcntl
import gzip
import hashlib
import json
import os
import random
import signal
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer

from lrm.checkpoint import MatrixCheckpoint, atomic_json, spectral_summary, sync_directory
from lrm.config import DATA_DIR, ROOT
from lrm.data import WIKI_DATE, stream_wikipedia, token_window_split, wikipedia_pool_path
from lrm.matrix import _length_batches, future_topk
from lrm.model import LM, MODELS


class InsufficientArticles(ValueError):
    pass


def reserved_size(args):
    return getattr(args, "max_n", None) or max(args.sizes)


def nested_sizes(args, target):
    candidates = list(getattr(args, "milestones", [2000])) + list(args.sizes) + [target]
    return sorted({n for n in candidates if n <= target})


def log(message):
    print(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {message}", flush=True)


def article_count(path):
    with gzip.open(path, "rt") as f:
        return sum(1 for _ in f)


def extended_pool(lang, seed, minimum):
    """Extend the cached article order, checking the entire old prefix exactly."""
    original = wikipedia_pool_path(lang, seed)
    extended = DATA_DIR / "wikipedia_scale" / original.name
    if extended.exists() and article_count(extended) >= minimum:
        return extended
    if original.exists() and article_count(original) >= minimum:
        return original
    extended.parent.mkdir(parents=True, exist_ok=True)
    tmp = extended.with_name(extended.name + ".tmp")
    log(f"prepare {lang}: streaming {minimum} articles; verify existing cached prefix")
    old = gzip.open(original, "rt") if original.exists() else None
    try:
        with gzip.open(tmp, "wt", encoding="utf-8") as dest:
            count = 0
            for text in stream_wikipedia(lang, seed):
                previous = next(old, None) if old is not None else None
                if previous is not None and json.loads(previous) != text:
                    raise ValueError(f"{lang}: downloaded article order differs from cached prefix")
                dest.write(json.dumps(text, ensure_ascii=False) + "\n")
                count += 1
                if count % 2000 == 0:
                    log(f"prepare {lang}: {count}/{minimum} articles")
                if count >= minimum:
                    break
            if count < minimum:
                raise ValueError(f"{lang}: only {count} articles available")
    finally:
        if old is not None:
            old.close()
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, extended)
    sync_directory(extended.parent)
    return extended


def sample_ids(pool, tokenizer, n, seed):
    # Same sampling rule as wikipedia_token_histories_futures, sampled ONCE at
    # max n. Smaller milestones use these exact prefixes, not separate draws.
    import re
    rng = random.Random(seed)
    hist, fut = [], []
    with gzip.open(pool, "rt", encoding="utf-8") as f:
        for line in f:
            if len(hist) >= n and len(fut) >= n:
                break
            text = json.loads(line)
            if len(text) < 400:
                continue
            text = re.sub(r"\s+", " ", text).strip()
            start = rng.randrange(0, max(1, len(text) - 3000))
            ids = tokenizer(text[start:start + 3000], add_special_tokens=False)["input_ids"]
            split = token_window_split(ids, 12, 48, rng)
            if split is None:
                continue
            want_hist = len(hist) < n and (len(fut) >= n or rng.random() < .5)
            if want_hist:
                hist.append(split[0])
            elif split[1]:
                fut.append(split[1])
    if len(hist) != n or len(fut) != n:
        raise InsufficientArticles(f"Insufficient cached articles: H={len(hist)}, F={len(fut)}; increase --pool-articles")
    return hist, fut


def prepare_manifest(args, lang, directory):
    path = directory / "samples.json"
    config = dict(model=args.model, lang=lang, max_n=reserved_size(args), seed=args.seed,
                  k=args.k, units="tokens", l_min=12, l_max=48, dtype="bfloat16")
    counts = yaml.safe_load((ROOT / "configs/languages.yaml").read_text())
    total_articles = counts.get(lang, {}).get("wiki_articles")
    if total_articles is not None and total_articles < 2 * config["max_n"]:
        raise ValueError(
            f"{lang}: only {total_articles:,} articles in the 20231101 snapshot, "
            f"but disjoint histories/futures require at least {2 * config['max_n']:,} "
            "before length filtering. Reduce n; repeating articles changes the experiment.")
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest["config"] != config:
            raise ValueError("Saved sampling configuration differs from requested run")
        return manifest
    model_path = getattr(args, "model_path", None)
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path) if model_path is not None else MODELS[args.model],
        local_files_only=model_path is not None)
    requested_articles = max(args.pool_articles, 2 * config["max_n"])
    if total_articles is not None:
        requested_articles = min(requested_articles, total_articles)
    while True:
        pool = extended_pool(lang, args.seed, requested_articles)
        log(f"sample {lang}: H=F={config['max_n']} from {pool}")
        try:
            hist, fut = sample_ids(pool, tokenizer, config["max_n"], args.seed)
            break
        except InsufficientArticles:
            if total_articles is None or requested_articles >= total_articles:
                raise
            requested_articles = min(total_articles, int(requested_articles * 1.5))
            log(f"{lang}: insufficient eligible articles; expand cache to {requested_articles:,}")
    snapshot_path = Path(getattr(tokenizer, "name_or_path", ""))
    manifest = dict(config=config, hist_ids=hist, fut_ids=fut, pool=str(pool),
                    tokenizer=str(snapshot_path), nested_sampling=True,
                    note=f"All milestones are exact prefixes of this n={config['max_n']} draw; "
                         "not the old standalone report samples")
    atomic_json(path, manifest)
    return manifest


def fill_to(checkpoint, lm, hist, fut, topk, target, args, stop):
    topk_device = torch.as_tensor(topk, device=lm.device)
    pairs_before, started = checkpoint.pairs, time.monotonic()
    total_needed = sum(max(0, target - int(v)) for v in checkpoint.filled[:target])
    log(f"compute n={target}: {total_needed:,} remaining pairs")
    for hi in range(target):
        if stop[0]:
            checkpoint.save(force=True)
            return False
        start = int(checkpoint.filled[hi])
        if start >= target:
            continue
        row = np.empty((target - start, args.k), dtype=np.float32)
        lengths = [len(lm.prefix) + len(hist[hi]) + len(f) for f in fut[start:target]]
        for batch in _length_batches(lengths, args.chunk_tokens, args.max_chunk):
            if stop[0]:
                checkpoint.save(force=True)
                return False  # in-flight row is deliberately recomputed on restart
            fi = [start + int(j) for j in batch]
            logits = lm.centered_logits_shared_prefix(lm.prefix + hist[hi], [fut[j] for j in fi])
            indices = torch.tensor(fi, device=lm.device)
            row[batch] = logits.gather(1, topk_device[indices]).cpu().numpy()
        committed = checkpoint.write_row(hi, start, row)
        if committed:
            elapsed = time.monotonic() - started
            rate = (checkpoint.pairs - pairs_before) / max(elapsed, 1e-6)
            remaining = sum(max(0, target - int(v)) for v in checkpoint.filled[:target])
            log(f"saved n={target} row={hi + 1}/{target} pairs={checkpoint.pairs:,} "
                f"rate={rate:.0f}/s eta={remaining / max(rate, 1e-6) / 3600:.2f}h")
    checkpoint.save(force=True)
    return True


def run_target(args, lang, target, directory, stop, loaded):
    manifest = prepare_manifest(args, lang, directory)
    hist, fut = manifest["hist_ids"], manifest["fut_ids"]
    topk_path = directory / "topk.npy"
    lm = loaded[0]
    model_path = getattr(args, "model_path", None)
    model_identity = {}
    if model_path is not None:
        model_identity = json.loads((Path(model_path) / "model_verified.json").read_text())
        if model_identity["repo"] != MODELS[args.model]:
            raise ValueError("Verified local weights do not match the requested model")
    if lm is None:
        log(f"load {args.model} bf16 on {torch.cuda.get_device_name(0)}")
        lm = loaded[0] = LM(args.model, dtype=torch.bfloat16, model_path=model_path)
        if args.compile:
            lm.base = torch.compile(lm.base, dynamic=True)
    if not topk_path.exists():
        topk = future_topk(lm, fut, args.k).numpy()
        tmp = topk_path.with_name("topk.tmp.npy")
        np.save(tmp, topk)
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, topk_path)
        sync_directory(directory)
    topk = np.load(topk_path)
    signature_data = (directory / "samples.json").read_bytes() + topk.tobytes()
    if model_identity:
        signature_data += json.dumps(model_identity, sort_keys=True).encode()
    signature = hashlib.sha256(signature_data).hexdigest()
    max_n = reserved_size(args)
    checkpoint = MatrixCheckpoint(directory, (max_n, max_n, args.k), signature, args.checkpoint_seconds)
    try:
        for n in nested_sizes(args, target):
            if not checkpoint.complete(n):
                if not fill_to(checkpoint, lm, hist, fut, topk, n, args, stop):
                    return False
            result = directory / f"n{n}.npy"
            if not result.exists():
                log(f"publish {lang} n={n}")
                checkpoint.snapshot(result, n)
            metadata_path = directory / f"n{n}.meta.json"
            if not metadata_path.exists():
                atomic_json(metadata_path, dict(
                    **manifest["config"], n_hist=n, n_fut=n, input_signature=signature,
                    sample_manifest="samples.json", topk="topk.npy", sample_prefix_n=n,
                    model_identity=model_identity,
                    hist_tokens=[len(h) for h in hist[:n]], fut_tokens=[len(f) for f in fut[:n]],
                    matrix=str(result), completed_at=datetime.now(timezone.utc).isoformat()))
            summary = directory / f"n{n}.spectrum.json"
            if not summary.exists():
                if stop[0]:
                    return False
                log(f"analyze {lang} n={n}: full float64 Gram spectrum")
                analysis = spectral_summary(np.load(result, mmap_mode="r"))
                atomic_json(summary, dict(**analysis, input_signature=signature))
                log(f"result {lang} n={n} alpha={analysis['alpha']:.6f} "
                    f"centered={analysis['alpha_centered']:.6f} analysis={analysis['seconds']:.1f}s")
        atomic_json(directory / f"n{target}.done.json", dict(n=target, signature=signature))
        return True
    finally:
        checkpoint.save(force=True)
        del checkpoint


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", required=True)
    ap.add_argument("--model", default="olmo2-1b", choices=list(MODELS))
    ap.add_argument("--model-path", type=Path, help="verified project-local model directory")
    ap.add_argument("--langs", nargs="+", default=["en"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[5000],
                    help="requested stopping points; default stops at 5000, not 10000")
    ap.add_argument("--max-n", type=int, default=10000,
                    help="reserve fixed samples/storage for later extension without resampling")
    ap.add_argument("--milestones", nargs="*", type=int, default=[300, 500, 1000, 2000, 3000],
                    help="additional nested matrices/spectra to save on the way to a stopping point")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--checkpoint-seconds", type=float, default=30)
    ap.add_argument("--pool-articles", type=int, default=32000)
    ap.add_argument("--chunk-tokens", type=int, default=12000)
    ap.add_argument("--max-chunk", type=int, default=256)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--prepare-only", action="store_true",
                    help="CPU-only article availability check and fixed-sample preparation; no model inference")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "scale10k")
    args = ap.parse_args()
    if min(args.sizes) < 300 or args.checkpoint_seconds <= 0:
        ap.error("sizes must be >=300 and checkpoint interval must be positive")
    if reserved_size(args) < max(args.sizes):
        ap.error("--max-n must be at least the largest requested --sizes value")
    if any(n < 300 for n in args.milestones):
        ap.error("milestones must be >=300")
    if args.prepare_only:
        for lang in args.langs:
            directory = args.out / args.model / lang
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / "worker.lock").open("a+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                manifest = prepare_manifest(args, lang, directory)
                log(f"prepared {lang}: {len(manifest['hist_ids'])} histories, {len(manifest['fut_ids'])} futures")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Run the tmux launcher from a GPU-enabled SSH terminal.")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    stop = [False]
    def request_stop(signum, frame):
        stop[0] = True
        log(f"signal {signum}: checkpoint and stop after current GPU batch")
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    # The lock lives on disk but flock ownership is kernel-managed: SIGKILL
    # releases it automatically, so no stale lock-file deletion is required.
    loaded = [None]
    tasks = [(n, lang) for n in sorted(set(args.sizes)) for lang in args.langs]
    while not stop[0]:
        pending, worked = False, False
        for n, lang in tasks:
            directory = args.out / args.model / lang
            directory.mkdir(parents=True, exist_ok=True)
            if (directory / f"n{n}.done.json").exists():
                continue
            pending = True
            with (directory / "worker.lock").open("a+") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if (directory / f"n{n}.done.json").exists():
                    continue
                log(f"worker={args.worker} claimed {lang} n={n}")
                atomic_json(directory / "owner.json", dict(worker=args.worker, pid=os.getpid(), target=n))
                if not run_target(args, lang, n, directory, stop, loaded):
                    return
                worked = True
                break
        if not pending:
            log("all requested runs complete")
            return
        if not worked:
            time.sleep(10)
    log("stopped; rerun the same launcher to resume")


if __name__ == "__main__":
    main()

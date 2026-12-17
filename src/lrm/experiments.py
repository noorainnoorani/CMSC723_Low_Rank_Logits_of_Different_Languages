"""Building runs (one saved extended logit matrix each) and the experiment grid as named stages.

    from lrm.experiments import build, run_stages
    build("olmo2-1b", "sw")                       # one matrix -> results/matrices/<tag>.{npy,json}
    run_stages(["paper", "tokwindow"])            # part of the grid in configs/experiments.yaml
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from .arrays import array_exists, save_array
from .config import CONFIG, MATRIX_DIR
from .data import polymath_histories_futures, wikipedia_histories_futures, wikipedia_token_histories_futures
from .matrix import extended_logit_matrix
from .model import LM
from .runs import run_tag, token_matched_range


def settings(model, lang, source="wikipedia", n_hist=300, n_fut=300, k=50, l_min=50, l_max=200,
             units="chars", match_tokens_to=None, seed=0, dtype="float32", out=MATRIX_DIR):
    """Resolve the full settings of a run (token-matched ranges included) and its tag."""
    if match_tokens_to:
        if units != "chars" or source != "wikipedia":
            raise ValueError("match_tokens_to applies to the Wikipedia character protocol only")
        l_min, l_max = token_matched_range(model, lang, match_tokens_to, seed, out)
    s = dict(model=model, lang=lang, source=source, n_hist=n_hist, n_fut=n_fut, k=k, l_min=l_min, l_max=l_max,
             units=units, seed=seed, dtype=dtype, token_matched_to=match_tokens_to)
    return s, run_tag(s)


def _sample(lm, s):
    """(history texts, future texts, history ids, future ids) for a run's source and protocol."""
    # For token windows, sample IDs directly and decode them to record character lengths.
    if s["units"] == "tokens":
        hist_ids, fut_ids = wikipedia_token_histories_futures(
            s["lang"], lm.encode, s["n_hist"], s["n_fut"], s["l_min"], s["l_max"], seed=s["seed"])
        return [lm.tok.decode(x) for x in hist_ids], [lm.tok.decode(x) for x in fut_ids], hist_ids, fut_ids
    if s["source"] == "polymath":
        hist, fut = polymath_histories_futures(s["lang"], s["n_hist"], s["n_fut"], seed=s["seed"])
    else:
        hist, fut = wikipedia_histories_futures(s["lang"], s["n_hist"], s["n_fut"], s["l_min"], s["l_max"], seed=s["seed"])
    return hist, fut, [lm.encode(h) for h in hist], [lm.encode(f) for f in fut]


def build(model, lang, lm=None, chunk_tokens=6000, max_chunk=64, out=MATRIX_DIR, **kwargs):
    """Build and save one run unless it already exists; returns its tag.

    Pass a loaded `lm` (an LM for `model` and the requested dtype) to reuse it across calls.
    `max_chunk` caps the futures per forward pass (raise it on large GPUs).
    Other keyword arguments are those of `settings`.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    s, tag = settings(model, lang, out=out, **kwargs)
    # Skip expensive inference when a matrix for the same settings already exists.
    if array_exists(out / f"{tag}.npy"):
        print("exists", tag)
        return tag
    torch.backends.cuda.matmul.allow_tf32 = False
    lm = lm or LM(model, dtype=getattr(torch, s["dtype"]))
    hist, fut, hist_ids, fut_ids = _sample(lm, s)
    # Verify that every sampling protocol returns the requested number of histories
    # and futures before constructing the logit matrix. This prevents incomplete
    # sampling from silently producing a matrix with incorrect dimensions.
    if len(hist_ids) != s["n_hist"] or len(fut_ids) != s["n_fut"]:
        raise RuntimeError(
            f"Sampling mismatch: expected "
            f"{s['n_hist']} histories and {s['n_fut']} futures, "
            f"but got {len(hist_ids)} histories and "
            f"{len(fut_ids)} futures."
        )
    t0 = time.time()
    M, topk = extended_logit_matrix(lm, hist_ids, fut_ids, s["k"], max_chunk=max_chunk, chunk_tokens=chunk_tokens)
    elapsed = time.time() - t0
    save_array(out / f"{tag}.npz", M)
    # Save settings, sample lengths, and column token IDs for later analysis.
    meta = dict(s, tag=tag, seconds=elapsed, vocab_size=lm.vocab_size,
                hist_tokens=[len(h) for h in hist_ids], fut_tokens=[len(f) for f in fut_ids],
                hist_chars_actual=[len(h) for h in hist], fut_chars_actual=[len(f) for f in fut],
                topk=topk.tolist())
    (out / f"{tag}.json").write_text(json.dumps(meta))
    print(f"done {tag} shape={M.shape} {elapsed:.0f}s "
          f"hist_tok={np.mean(meta['hist_tokens']):.1f} fut_tok={np.mean(meta['fut_tokens']):.1f}")
    return tag


def _stage_runs(stage):
    """Keyword arguments of `build` for every run in a stage of configs/experiments.yaml."""
    # Expand each stage into combinations of model, language, and sampling protocol.
    c = CONFIG
    common = dict(n_hist=c["n"], n_fut=c["n"], k=c["k"])
    window = dict(units="tokens", l_min=c["token_window"][0], l_max=c["token_window"][1])
    wiki = c["wikipedia_langs"]
    if stage == "paper":
        return [dict(model=m, lang=l, **common) for m in c["models"] for l in wiki]
    if stage == "tokwindow":
        return [dict(model=m, lang=l, **common, **window) for m in c["models"] for l in wiki]
    if stage == "tokmatched":  # reads tokens-per-character from the paper stage of the same model
        ref = c["token_match_reference"]
        return [dict(model=m, lang=l, match_tokens_to=ref, **common) for m in c["models"] for l in wiki if l != ref]
    if stage == "untrained":
        return [dict(model=c["untrained"], lang=l, **common, **extra) for l in wiki for extra in ({}, window)]
    if stage == "polymath":
        return [dict(model=m, lang=l, source="polymath", n_hist=c["n_polymath"], n_fut=c["n_polymath"], k=c["k"])
                for m in c["models"] for l in c["polymath_langs"]]
    if stage == "replicates":
        return [dict(model=c["models"][0], lang=l, seed=s, **common, **window)
                for s in c["seeds"] if s != 0 for l in wiki]
    raise ValueError(f"unknown stage {stage!r}; choose from {STAGES}")


STAGES = ("paper", "tokwindow", "tokmatched", "untrained", "polymath", "replicates")


def run_stages(stages=STAGES, dtype="float32", chunk_tokens=6000, out=MATRIX_DIR):
    """Build every missing run of the given stages, loading each model once per stage."""
    # Group runs by model and load it only when at least one matrix is missing.
    for stage in stages:
        print(f"== stage {stage}")
        runs = _stage_runs(stage)
        for model in dict.fromkeys(r["model"] for r in runs):
            lm = None
            for r in (r for r in runs if r["model"] == model):
                tag = settings(**r, dtype=dtype, out=out)[1]
                if array_exists(Path(out) / f"{tag}.npy"):
                    print("exists", tag)
                    continue
                lm = lm or LM(model, dtype=getattr(torch, dtype))  # load only if something is missing
                build(lm=lm, chunk_tokens=chunk_tokens, out=out, dtype=dtype, **r)
            del lm
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

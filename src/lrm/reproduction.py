"""Reproduction of Golowich, Liu & Shetty (2025), Sec. 3 / App. A.1: singular values and low-rank KL
of L_{M,50}(H, F) for |H| = |F| = 10^4 histories/futures from the wiki split of olmo-mix-1124.

Choices the paper leaves open, and how they are resolved here:
  - Rounding "to the nearest full word" is applied to the history cut only. The future of a document
    is window[l:] at the drawn l. This reproduces the paper's count of ~60 zero-length futures in
    10^4 (rounding futures too gives ~155); see results/reproduction/samples.json.
  - Text is used raw (no whitespace normalization); the window start is not moved to a word start.
  - Every sequence starts with the special tokens the tokenizer adds by default (BOS for Llama and
    Gemma, nothing for OLMo-2 and Mamba).
  - Low-rank KL uses the exact truncated SVD (from the Gram eigenvectors) and, as in the paper,
    torch.svd_lowrank; both are stored.
"""
import gzip
import json
import os
import random
import re
from pathlib import Path

import numpy as np

from .config import RESULTS

OUT = Path(os.environ.get("LRM_REPRO_OUT", RESULTS / "reproduction"))
WIKI_REPO = "allenai/olmo-mix-1124"
WIKI_FILES = ["data/wiki/wiki-0000.json.gz", "data/wiki/wiki-0001.json.gz"]
DOWNSIZE = (16, 8, 4, 2, 1)  # "Downsized by i x": first |H|/sqrt(i) histories and |F|/sqrt(i) futures
KL_RANKS = (1, 2, 5, 10, 20, 50, 100, 200, 500)

# Paper names -> (Hugging Face repo, revision). Llama and Gemma are ungated mirrors whose
# model.safetensors has the same LFS sha256 as meta-llama/Llama-3.2-1B and google/gemma-3-1b-pt.
MODELS = {
    "olmo1b": ("allenai/OLMo-2-0425-1B", None),
    "olmo1b-ckpt0": ("allenai/OLMo-2-0425-1B", "stage1-step0-tokens0B"),
    "llama1b": ("unsloth/Llama-3.2-1B", None),
    "gemma1b": ("unsloth/gemma-3-1b-pt", None),
    "mamba1.4b": ("state-spaces/mamba-1.4b-hf", None),
    "olmo7b": ("allenai/OLMo-2-1124-7B", None),
}
# Immutable checkpoints used by the recorded runs. Keep revision labels above for run signatures.
MODEL_COMMITS = {
    "olmo1b": "a1847dff35000b4271fa70afc5db10fd29fedbdf",
    "olmo1b-ckpt0": "dd91cb507d2b36a0fd265d89a488be8c9b36f3a6",
    "llama1b": "9535bd9b1d1dea6acafbdc4813b728796aeb28da",
    "gemma1b": "34a98bf3eaecc08c699516f625eb5e56e4c5d99d",
    "mamba1.4b": "6e46eae61c27280517feef46f536d16b91076f08",
    "olmo7b": "7df9a82518afdecae4e8c026b27adccc8c1f0032",
}
PAPER_ALPHA = {"olmo1b": 0.561, "olmo1b-ckpt0": 0.374, "llama1b": 0.573, "gemma1b": 0.565,
               "mamba1.4b": 0.563, "olmo7b": 0.536}


def wiki_files():
    from huggingface_hub import hf_hub_download
    return [hf_hub_download(WIKI_REPO, f, repo_type="dataset") for f in WIKI_FILES]


def iter_wiki():
    for path in wiki_files():
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)["text"]


def round_to_word(win, l):
    """Move a cut position to the nearest whitespace character (keep it if there is none)."""
    spaces = [m.start() for m in re.finditer(r"\s", win)]
    return min(spaces, key=lambda p: abs(p - l)) if spaces else l


def paper_histories_futures(n, l_min=50, l_max=200, seed=0):
    """App. A.1.1: 2n distinct random documents of >= l_max characters; a uniformly random window of
    l_max characters each; l ~ Unif{l_min..l_max}. Histories are window[:l] (rounded to a word),
    futures window[l:]. Returns (histories, futures, stats); zero-length futures are dropped."""
    # First sample eligible document indices by length; on the second pass retain only selected texts.
    lengths = np.fromiter((len(t) for t in iter_wiki()), dtype=np.int64)
    eligible = np.flatnonzero(lengths >= l_max)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(eligible, 2 * n, replace=False)  # random order: first n -> H, rest -> F
    role = {int(d): i for i, d in enumerate(chosen)}
    docs = [None] * (2 * n)
    for d, t in enumerate(iter_wiki()):
        if d in role:
            docs[role[d]] = t
    # Use the first half of the documents for histories and the second half for futures, sampling a window from each.
    cut = random.Random(seed)
    hist, fut = [], []
    for i, t in enumerate(docs):
        start = cut.randrange(0, len(t) - l_max + 1)
        win = t[start:start + l_max]
        l = cut.randint(l_min, l_max)
        if i < n:
            hist.append(win[:round_to_word(win, l)] or win[:l])
        else:
            fut.append(win[l:])
    kept = [f for f in fut if len(f) > 0]
    stats = dict(documents=int(len(lengths)), eligible=int(len(eligible)), sampled=2 * n,
                 histories=len(hist), futures_drawn=len(fut), zero_length_futures=len(fut) - len(kept),
                 doc_index_hist=chosen[:n].tolist(), doc_index_fut=chosen[n:].tolist())
    return hist, kept, stats


def fit_power_law_paper(s):
    """App. A.1.1: drop the largest singular value, renumber the rest sigma_1..sigma_{n-1}, and regress
    log sigma_i on (1, log(i/n), log((n-i)/n)) with weight 1/i. Returns (alpha, beta, c)."""
    n = len(s)
    i = np.arange(1, n)
    y = np.log(s[1:])
    X = np.stack([np.ones_like(y), np.log(i / n), np.log((n - i) / n)], 1)
    w = np.sqrt(1.0 / i)
    coef, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
    return -coef[1], coef[2], coef[0]


def downsized_shape(n_hist, n_fut, factor):
    return int(n_hist / np.sqrt(factor)), int(n_fut / np.sqrt(factor))


def block_ranges(n_hist, rows):
    return [(a, min(a + rows, n_hist)) for a in range(0, n_hist, rows)]


def model_dir(model):
    return OUT / model


def load_samples():
    return json.loads((OUT / "samples.json").read_text())


def open_blocks(model):
    """Read-only memmaps of the finished row blocks, as [(row_start, row_end, array [rows, nF, k])]."""
    d = model_dir(model)
    meta = json.loads((d / "run.json").read_text())
    out = []
    for a, b in block_ranges(meta["n_hist"], meta["block_rows"]):
        arr = np.load(d / "blocks" / f"rows{a:05d}-{b:05d}" / "matrix.partial.npy", mmap_mode="r")
        out.append((a, b, arr.reshape(b - a, meta["n_fut"], meta["k"])))
    return meta, out


def read_columns(blocks, rows, f0, f1):
    """Rows [0, rows) and futures [f0, f1) of the matrix as float32 [rows, (f1 - f0) * k]."""
    parts = [arr[: max(0, min(b, rows) - a), f0:f1] for a, b, arr in blocks if a < rows]
    x = np.concatenate(parts, 0)
    return x.reshape(x.shape[0], -1)


def save_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value))
    tmp.replace(path)


def _kl_rows(P_logits, Q_logits):
    """Sum over (h, f) of KL(softmax P || softmax Q) along the last axis (k selected tokens)."""
    import torch
    lp, lq = torch.log_softmax(P_logits, -1), torch.log_softmax(Q_logits, -1)
    return float((lp.exp() * (lp - lq)).sum())


def _resident_matrix(blocks, nH, nF, k, device):
    """The whole matrix on the GPU, read once and sequentially; a thread reads the next row block from
    disk while the previous one is copied to the device. Returns None if it does not fit."""
    import queue
    import threading
    import torch
    try:
        M = torch.empty((nH, nF * k), dtype=torch.float32, device=device)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None
    # Overlap disk reads for the next block with GPU transfer of the current block.
    q = queue.Queue(maxsize=2)

    def reader():
        for a, b, arr in blocks:
            q.put((a, b, np.array(arr).reshape(b - a, -1)))  # np.array forces the disk read here
        q.put(None)
    threading.Thread(target=reader, daemon=True).start()
    while (item := q.get()) is not None:
        a, b, x = item
        M[a:b].copy_(torch.from_numpy(x))
    return M


def analyze(model, device="cuda", chunk_futures=64, lowrank=True):
    """Spectra, power-law fits and low-rank KL curves for the full matrix and its downsized copies.

    One pass over future-ordered columns accumulates the float64 Gram matrix; at each downsized future
    count the leading |H|/sqrt(i) block is saved, so every size gets its exact singular values.
    The matrix is read from disk once and kept on the GPU (~20 GB at n = 10^4); if it does not fit,
    columns are streamed from the row blocks instead.
    """
    import time
    import torch
    from .analysis import fit_power_law

    started = time.monotonic()
    meta, blocks = open_blocks(model)
    nH, nF, k = meta["n_hist"], meta["n_fut"], meta["k"]
    M = _resident_matrix(blocks, nH, nF, k, device)
    loaded = time.monotonic() - started
    if M is not None:
        def columns(rows, f0, f1):
            return M[:rows, f0 * k:f1 * k]
    else:
        chunk_futures = max(chunk_futures, 512)  # longer contiguous reads per row when streaming

        def columns(rows, f0, f1):
            return torch.from_numpy(read_columns(blocks, rows, f0, f1)).to(device)
    # Accumulate future columns in order, saving the Gram matrix when each downsized width is reached.
    sizes = {i: downsized_shape(nH, nF, i) for i in DOWNSIZE}
    cuts = sorted({nf for _, nf in sizes.values()})
    gram = torch.zeros((nH, nH), dtype=torch.float64, device=device)
    saved, f0 = {}, 0
    with torch.no_grad():
        for cut in cuts:
            while f0 < cut:
                f1 = min(f0 + chunk_futures, cut)
                x = columns(nH, f0, f1).double()
                gram.addmm_(x, x.T)
                f0 = f1
            for i, (nh, nf) in sizes.items():
                if nf == cut:
                    saved[i] = gram[:nh, :nh].clone()
        del gram, x
        topk_vals = torch.from_numpy(np.load(model_dir(model) / "topk_vals.npy")).to(device)
        out = dict(model=model, repo=meta["repo"], revision=meta["revision"], n_hist=nH, n_fut=nF, k=k,
                   paper_alpha=PAPER_ALPHA.get(model), gpu_resident=M is not None, load_seconds=loaded, sizes={})
        for i in DOWNSIZE:
            nh, nf = sizes[i]
            evals, evecs = torch.linalg.eigh(saved.pop(i))
            evals, evecs = evals.flip(0), evecs.flip(1)
            s = (evals.clamp_min(0).sqrt() / np.sqrt(nh * nf * k)).cpu().numpy()
            alpha, beta, c = fit_power_law_paper(s)
            ranks = [r for r in KL_RANKS if r < nh]
            # Gram eigenvectors are left singular vectors, so U Uᵀ M gives a low-rank approximation.
            U = evecs[:, :max(ranks)].float()
            kl = {r: 0.0 for r in ranks}
            kl_rank1_baseline = 0.0
            for g0 in range(0, nf, chunk_futures):
                g1 = min(g0 + chunk_futures, nf)
                x = columns(nh, g0, g1)
                proj = U.T @ x
                L = x.view(nh, g1 - g0, k)
                for r in ranks:
                    kl[r] += _kl_rows(L, (U[:, :r] @ proj[:r]).view(nh, g1 - g0, k))
                # Also measure KL against the future-only logits as a history-independent baseline.
                kl_rank1_baseline += _kl_rows(L, topk_vals[g0:g1].expand(nh, -1, -1))
            entry = dict(shape=[nh, nf * k], alpha=float(alpha), beta=float(beta), intercept=float(c),
                         alpha_repo_fit=float(fit_power_law(s)[0]), sv=s.tolist(),
                         kl_exact={str(r): v / (nh * nf) for r, v in kl.items()},
                         kl_rank1_baseline=kl_rank1_baseline / (nh * nf))
            if lowrank:
                sub = M[:nh, :nf * k] if M is not None else None
                entry["kl_svd_lowrank"] = _kl_svd_lowrank(blocks, nh, nf, k, ranks, device, sub)
            out["sizes"][str(i)] = entry
            del evecs, U
            torch.cuda.empty_cache()
    del M
    torch.cuda.empty_cache()
    out["seconds"] = time.monotonic() - started
    save_json(model_dir(model) / "analysis.json", out)
    return out


def _kl_svd_lowrank(blocks, nh, nf, k, ranks, device, M=None, seed=0):
    """As in the paper (App. A.1.3): torch.svd_lowrank, then keep the r largest singular values."""
    import torch
    try:
        torch.manual_seed(seed)
        if M is None:
            M = torch.from_numpy(read_columns(blocks, nh, 0, nf)).to(device)
        U, S, V = torch.svd_lowrank(M, q=max(ranks))
        kl = {}
        for r in ranks:
            total = 0.0
            for g0 in range(0, nf, 64):
                g1 = min(g0 + 64, nf)
                A = (U[:, :r] * S[:r]) @ V[g0 * k:g1 * k, :r].T
                total += _kl_rows(M[:, g0 * k:g1 * k].view(nh, g1 - g0, k), A.view(nh, g1 - g0, k))
            kl[str(r)] = total / (nh * nf)
        del U, S, V
        return kl
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None

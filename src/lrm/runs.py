"""Naming, protocol labels and loading of saved extended-logit-matrix runs.

Every run is a pair <tag>.npz (legacy .npy) / <tag>.json in one directory (default results/matrices). The tag
encodes everything that distinguishes runs, so no two configurations can collide.
"""
import json
import re
from pathlib import Path

import numpy as np

from .arrays import array_path
from .config import MATRIX_DIR

PAPER_CHARS = (50, 200)  # Golowich et al. (2025), App. A.1.2


def run_tag(meta):
    # Combine experiment settings into a filename that identifies the saved matrix.
    model = meta["model"].replace("@", "-")
    if meta["source"] == "polymath":
        length = "parallel"
    else:
        length = f"{meta.get('units', 'chars')}{meta['l_min']}-{meta['l_max']}"
    tag = f"{meta['source']}_{model}_{meta['lang']}_{length}_H{meta['n_hist']}_F{meta['n_fut']}_k{meta['k']}_s{meta['seed']}"
    dtype = meta.get("dtype", "float32")
    return tag if dtype == "float32" else f"{tag}_{dtype}"


def protocol(meta):
    """Human-readable length protocol, used to group runs in tables and figures."""
    if meta["source"] == "polymath":
        p = "PolyMath (parallel)"
    elif meta.get("fixed_tokens"):
        # Seed-variability runs (scripts/seed_variability.py): every history and future has exactly this many tokens.
        p = f"fixed {meta['fixed_tokens']} tokens"
    elif meta.get("units", "chars") == "tokens":
        p = "token window"
    elif meta.get("token_matched_to"):
        p = "char, token-matched"
    else:
        p = "char (paper)"
    return p + (" · untrained" if "@" in meta["model"] else "")


FIXED_TAG = re.compile(r"_fixed\d+_.*_s(\d+)(?:_|$)")


def load_runs(directory=MATRIX_DIR, fixed_seeds=0):
    """Yield (meta, npy_path) for every saved run; meta gains 'protocol', 'base_model', 'revision'.

    Fixed-token seed-variability runs (thousands of them) are skipped unless their seed is below
    `fixed_seeds`; the filter reads the file name, so skipped runs' large JSONs are never parsed."""
    for p in sorted(Path(directory).glob("*.json")):
        fixed = FIXED_TAG.search(p.stem)
        if fixed and int(fixed.group(1)) >= fixed_seeds:
            continue
        meta = json.loads(p.read_text())
        if meta.get("fixed_tokens"):
            n = meta["fixed_tokens"]
            meta.setdefault("units", "tokens")
            meta.setdefault("hist_tokens", [n] * meta["n_hist"])
            meta.setdefault("fut_tokens", [n] * meta["n_fut"])
        meta.setdefault("units", "chars")
        meta["protocol"] = protocol(meta)
        meta["base_model"], _, meta["revision"] = meta["model"].partition("@")
        yield meta, array_path(p.with_suffix(".npz"))


def tokens_per_char(meta):
    return np.sum(meta["hist_tokens"]) / np.sum(meta["hist_chars_actual"])


def token_matched_range(model, lang, ref_lang, seed=0, directory=MATRIX_DIR):
    """Character range for `lang` whose mean token length matches `ref_lang` under the paper's
    50-200 character protocol, using the tokens-per-character ratios of existing char-protocol runs."""
    # Compare tokens per character in existing runs to adjust the target language’s character window.
    tpc = {}
    for meta, _ in load_runs(directory):
        if (meta["model"] == model and meta["protocol"] == "char (paper)" and meta["seed"] == seed
                and meta["lang"] in (lang, ref_lang)):
            tpc[meta["lang"]] = tokens_per_char(meta)
    missing = {lang, ref_lang} - set(tpc)
    if missing:
        raise FileNotFoundError(f"run the char (paper) protocol first for {model}: {sorted(missing)}")
    r = tpc[ref_lang] / tpc[lang]
    return max(4, round(PAPER_CHARS[0] * r)), max(12, round(PAPER_CHARS[1] * r))

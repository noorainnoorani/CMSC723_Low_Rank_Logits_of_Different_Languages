"""Sampling of histories and futures from multilingual text sources."""
import gzip
import json
import random
import re

from datasets import load_dataset

from .config import DATA_DIR

WIKI_DATE = "20231101"
WIKI_SHUFFLE_BUFFER = 10_000


def wikipedia_pool_path(lang, seed):
    return DATA_DIR / "wikipedia" / f"{WIKI_DATE}.{lang}.seed{seed}.jsonl.gz"


def stream_wikipedia(lang, seed=0):
    """Articles of wikimedia/wikipedia in a seeded streaming-shuffle order (downloads lazily)."""
    ds = load_dataset("wikimedia/wikipedia", f"{WIKI_DATE}.{lang}", split="train", streaming=True)
    for ex in ds.shuffle(seed=seed, buffer_size=WIKI_SHUFFLE_BUFFER):
        yield ex["text"]


def iter_wikipedia(lang, seed=0):
    """Same order as stream_wikipedia, read from the local pool written by scripts/prepare.py if present."""
    # Prefer the prepared local pool; stream the dataset when no pool is available.
    path = wikipedia_pool_path(lang, seed)
    if not path.exists():
        yield from stream_wikipedia(lang, seed)
        return
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)
    raise RuntimeError(f"{path} is exhausted; rerun scripts/prepare.py with a larger --pool")


def window_split(text, l_min, l_max, rng, snap=True):
    """Golowich et al. (2025, App. A.1.1): take a random contiguous window of l_max characters,
    draw l ~ Unif[l_min, l_max], and split it into prefix window[:l] and suffix window[l:].
    The split point is rounded to the nearest word boundary when the script uses spaces."""
    # Normalize whitespace, choose a character window, and snap the split to a word boundary when possible.
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) < l_max:
        return None
    start = rng.randrange(0, len(text) - l_max + 1)
    win = text[start:start + l_max]
    # Snapping tolerances scale with the window (20 / 15 chars at the paper's l_max = 200).
    start_tol, split_tol = max(2, l_max // 10), max(2, round(0.075 * l_max))
    if snap and start > 0 and " " in win[:start_tol]:
        # avoid starting mid-word
        cut = win.index(" ") + 1
        win = text[start + cut:start + cut + l_max]
    l = rng.randint(l_min, l_max)
    if snap:
        spaces = [m.start() for m in re.finditer(" ", win)]
        if spaces:
            near = min(spaces + [len(win)], key=lambda p: abs(p - l))
            if abs(near - l) <= split_tol:
                l = near
    return win[:l].strip(), win[l:].strip()


def split_histories_futures(texts, n_hist, n_fut, l_min, l_max, seed):
    """Histories are prefixes from one half of the texts, futures are suffixes from the other half."""
    rng = random.Random(seed)
    # Assign each text to either the history set or the future set, never both.
    hist, fut = [], []
    for t in texts:
        if len(hist) >= n_hist and len(fut) >= n_fut:
            break
        want_hist = len(hist) < n_hist and (len(fut) >= n_fut or rng.random() < 0.5)
        r = window_split(t, l_min, l_max, rng)
        if r is None:
            continue
        if want_hist and r[0]:
            hist.append(r[0])
        elif not want_hist and r[1]:  # zero-length futures are dropped, as in the paper
            fut.append(r[1])
    if len(hist) < n_hist or len(fut) < n_fut:
        raise RuntimeError(f"not enough text: {len(hist)} histories, {len(fut)} futures")
    return hist, fut


def wikipedia_histories_futures(lang, n_hist, n_fut, l_min=50, l_max=200, seed=0, min_article_chars=400):
    texts = []
    need = int(1.5 * (n_hist + n_fut)) + 100
    for t in iter_wikipedia(lang, seed=seed):
        if len(t) >= min_article_chars:
            texts.append(t)
        if len(texts) >= need:
            break
    return split_histories_futures(texts, n_hist, n_fut, l_min, l_max, seed)


POLYMATH_LEVELS = ("low", "medium", "high", "top")


POLYMATH_DIR = DATA_DIR / "polymath"


def load_polymath(lang):
    """All 500 PolyMath questions for a language, keyed by the language-independent problem id.
    Reads data/polymath/ (scripts/prepare.py) if present, otherwise the Hugging Face Hub."""
    out = {}
    for lv in POLYMATH_LEVELS:
        local = POLYMATH_DIR / lang / f"{lv}.parquet"
        if local.exists():
            d = load_dataset("parquet", data_files={"x": str(local)})["x"]
        else:
            d = load_dataset("Qwen/PolyMath", data_files={"x": f"{lang}/{lv}.parquet"})["x"]
        for ex in d:
            # ids look like "low-en-0"; drop the language code so ids align across languages
            level, _, idx = ex["id"].split("-")
            out[f"{level}-{idx}"] = re.sub(r"\s+", " ", ex["question"]).strip()
    return out


def _split_at_fraction(text, frac, snap=True):
    # Use the same fractional cut across languages, snapping to a nearby word boundary when possible.
    l = int(round(frac * len(text)))
    if snap:
        spaces = [m.start() for m in re.finditer(" ", text)]
        if spaces:
            near = min(spaces, key=lambda p: abs(p - l))
            if abs(near - l) <= 0.1 * len(text):
                l = near
    return text[:l].strip(), text[l:].strip()


def polymath_histories_futures(lang, n_hist, n_fut, frac_min=0.25, frac_max=0.9, seed=0):
    """Parallel (content-matched) histories and futures from PolyMath.

    The problem ids, their assignment to H or F, and the split fraction of each question are drawn
    from a language-independent RNG, so every language sees the same problems cut at the same
    relative position. Histories are question prefixes, futures are suffixes.
    """
    qs = load_polymath(lang)
    ids = sorted(qs)
    rng = random.Random(seed)
    rng.shuffle(ids)
    if n_hist + n_fut > len(ids):
        raise ValueError(f"PolyMath has only {len(ids)} problems")
    fracs = {i: rng.uniform(frac_min, frac_max) for i in ids}
    hist = [_split_at_fraction(qs[i], fracs[i])[0] for i in ids[:n_hist]]
    fut = [_split_at_fraction(qs[i], fracs[i])[1] for i in ids[n_hist:n_hist + n_fut]]
    return hist, fut


def token_window_split(ids, l_min, l_max, rng):
    """Token-unit analogue of window_split: random window of l_max tokens split at l ~ Unif[l_min, l_max]."""
    if len(ids) < l_max + 2:
        return None
    start = rng.randrange(1, len(ids) - l_max)  # skip the first token, which may be a partial piece
    win = ids[start:start + l_max]
    l = rng.randint(l_min, l_max)
    return win[:l], win[l:]


def wikipedia_token_histories_futures(lang, encode, n_hist, n_fut, l_min, l_max, seed=0, min_article_chars=400):
    """Histories/futures whose lengths are controlled in tokens of the given tokenizer (not characters)."""
    rng = random.Random(seed)
    hist, fut = [], []
    for t in iter_wikipedia(lang, seed=seed):
        if len(hist) >= n_hist and len(fut) >= n_fut:
            break
        if len(t) < min_article_chars:
            continue
        t = re.sub(r"\s+", " ", t).strip()
        # Limit tokenization of long articles by first selecting at most 3000 characters.
        s = rng.randrange(0, max(1, len(t) - 3000))
        r = token_window_split(encode(t[s:s + 3000]), l_min, l_max, rng)
        if r is None:
            continue
        want_hist = len(hist) < n_hist and (len(fut) >= n_fut or rng.random() < 0.5)
        if want_hist:
            hist.append(r[0])
        elif r[1]:
            fut.append(r[1])
    return hist, fut

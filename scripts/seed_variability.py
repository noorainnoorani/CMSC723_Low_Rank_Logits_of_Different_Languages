"""Fixed 48-token histories and futures, n=300 (or --n), bf16, 300 sampling seeds."""
import argparse
import fcntl
import json
import random
import re
import numpy as np
import torch
from datasets import load_dataset
from lrm.arrays import array_exists, save_array
from lrm.config import CONFIG, MATRIX_DIR, DATA_DIR
from lrm.data import iter_wikipedia, token_window_split, wikipedia_pool_path
from lrm.matrix import extended_logit_matrix
from lrm.model import LM

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--model', default='olmo2-1b', help='key of lrm.model.MODELS, e.g. olmo2-7b')
p.add_argument('--worker', type=int, default=0)
p.add_argument('--workers', type=int, default=1)
p.add_argument('--seeds', type=int, nargs='+', default=list(range(300)))
p.add_argument('--n', type=int, default=300, help='histories = futures per matrix')
p.add_argument('--chunk-tokens', type=int, default=6000)
p.add_argument('--max-chunk', type=int, default=64)
p.add_argument('--claim', action='store_true',
               help='ignore --worker/--workers: take the next run no other worker holds (flock on <tag>.lock), '
                    'so workers can be added or stopped at any time')
p.add_argument('--tasks', help='JSON list of (seed, language) runs shared by all workers')
p.add_argument('--l-min', type=int, default=48,
               help='<48: conventional token window (48 tokens split at l~Unif[l_min,48]; H=prefix, F=suffix), '
                    'saved under results/matrices/token_window_seeds')
a = p.parse_args()
if not torch.cuda.is_available():
    raise SystemExit('CUDA is required')
lm = None
runs = json.load(open(a.tasks)) if a.tasks else [(s, l) for s in a.seeds for l in CONFIG['wikipedia_langs']]
for i, (seed, lang) in enumerate(runs):
    if not a.claim and i % a.workers != a.worker:
        continue
    fixed = a.l_min == 48
    tag = f'wikipedia_{a.model}_{lang}_{"fixed48" if fixed else f"tokens{a.l_min}-48"}_H{a.n}_F{a.n}_k50_s{seed}_bfloat16'
    out = MATRIX_DIR if fixed else MATRIX_DIR / 'token_window_seeds'
    out.mkdir(parents=True, exist_ok=True)
    # Names come from the tag; Path.with_suffix would cut model names with a dot (qwen3-0.6b) at the dot.
    path = {ext: out / f'{tag}.{ext}' for ext in ('json', 'npy', 'lock')}
    if path['json'].exists() and array_exists(path['npy']):
        continue
    if a.claim:
        claim = open(path['lock'], 'w')  # released when this process exits or closes it
        try:
            fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            claim.close()
            continue
        if path['json'].exists() and array_exists(path['npy']):
            claim.close()
            continue
    print('start', tag, flush=True)
    lm = lm or LM(a.model, dtype=torch.bfloat16)
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = random.Random(seed)
    hist, fut = [], []
    # The prepared pools hold only enough articles for n=300; larger draws always use the local parquet shuffle.
    if a.n == 300 and wikipedia_pool_path(lang, seed).exists():
        articles = iter_wikipedia(lang, seed=seed)
    else:
        files = sorted(str(p) for p in (DATA_DIR / 'wikipedia_full' / f'20231101.{lang}').glob('*.parquet'))
        assert files, f'Local Wikipedia files missing: {lang}'
        dataset = load_dataset('parquet', data_files=files, split='train', streaming=True)
        articles = (row['text'] for row in dataset.shuffle(seed=seed, buffer_size=10000))
    print('local Wikipedia', lang, seed, flush=True)
    for text in articles:
        if len(hist) == a.n and len(fut) == a.n:
            break
        if len(text) < 400:
            continue
        text = re.sub(r'\s+', ' ', text).strip()
        start = rng.randrange(0, max(1, len(text) - 3000))
        sample = token_window_split(lm.encode(text[start:start + 3000]), a.l_min, 48, rng)
        if sample is None:
            continue
        # One article contributes to exactly one set. Both sets contain 48-token spans.
        target = hist if len(hist) < a.n and (len(fut) == a.n or rng.random() < .5) else fut
        part = 0 if fixed or target is hist else 1  # window mode: futures are suffixes; empty ones are dropped
        if sample[part]:
            target.append(sample[part])
    assert len(hist) == len(fut) == a.n, f'{lang} seed {seed}: only {len(hist)} H / {len(fut)} F'
    assert not fixed or all(len(ids) == 48 for ids in hist + fut)
    M, topk = extended_logit_matrix(lm, hist, fut, 50, max_chunk=a.max_chunk, chunk_tokens=a.chunk_tokens)
    save_array(path['npy'], M)
    path['json'].write_text(json.dumps(dict(
        model=a.model, source='wikipedia', lang=lang, seed=seed, tag=tag,
        n_hist=a.n, n_fut=a.n, k=50, dtype='bfloat16',
        **(dict(fixed_tokens=48) if fixed else dict(units='tokens', l_min=a.l_min, l_max=48,
                                                     hist_tokens=[len(x) for x in hist], fut_tokens=[len(x) for x in fut])),
        hist_ids=hist, fut_ids=fut, topk=topk.tolist(), shape=list(M.shape))))
    print('done', tag, flush=True)
    if a.claim:
        claim.close()

"""Fixed 48-token histories and futures, n=300, bf16, 300 sampling seeds."""
import argparse
import json
import random
import re
import numpy as np
import torch
from datasets import load_dataset
from lrm.config import CONFIG, MATRIX_DIR, DATA_DIR
from lrm.data import iter_wikipedia, token_window_split, wikipedia_pool_path
from lrm.matrix import extended_logit_matrix
from lrm.model import LM

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--worker', type=int, default=0)
p.add_argument('--workers', type=int, default=1)
p.add_argument('--seeds', type=int, nargs='+', default=list(range(300)))
p.add_argument('--tasks', help='JSON list of (seed, language) runs shared by all workers')
a = p.parse_args()
if not torch.cuda.is_available():
    raise SystemExit('CUDA is required')
lm = None
runs = json.load(open(a.tasks)) if a.tasks else [(s, l) for s in a.seeds for l in CONFIG['wikipedia_langs']]
for i, (seed, lang) in enumerate(runs):
    if i % a.workers != a.worker:
        continue
    tag = f'wikipedia_olmo2-1b_{lang}_fixed48_H300_F300_k50_s{seed}_bfloat16'
    path = MATRIX_DIR / tag
    if path.with_suffix('.json').exists() and path.with_suffix('.npy').exists():
        continue
    print('start', tag, flush=True)
    lm = lm or LM('olmo2-1b', dtype=torch.bfloat16)
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = random.Random(seed)
    hist, fut = [], []
    if wikipedia_pool_path(lang, seed).exists():
        articles = iter_wikipedia(lang, seed=seed)
    else:
        files = sorted(str(p) for p in (DATA_DIR / 'wikipedia_full' / f'20231101.{lang}').glob('*.parquet'))
        assert files, f'Local Wikipedia files missing: {lang}'
        dataset = load_dataset('parquet', data_files=files, split='train', streaming=True)
        articles = (row['text'] for row in dataset.shuffle(seed=seed, buffer_size=10000))
    print('local Wikipedia', lang, seed, flush=True)
    for text in articles:
        if len(hist) == 300 and len(fut) == 300:
            break
        if len(text) < 400:
            continue
        text = re.sub(r'\s+', ' ', text).strip()
        start = rng.randrange(0, max(1, len(text) - 3000))
        sample = token_window_split(lm.encode(text[start:start + 3000]), 48, 48, rng)
        if sample is None:
            continue
        # One article contributes to exactly one set. Both sets contain 48-token spans.
        target = hist if len(hist) < 300 and (len(fut) == 300 or rng.random() < .5) else fut
        target.append(sample[0])
    assert len(hist) == len(fut) == 300
    assert all(len(ids) == 48 for ids in hist + fut)
    M, topk = extended_logit_matrix(lm, hist, fut, 50)
    np.save(path.with_suffix('.npy'), M)
    path.with_suffix('.json').write_text(json.dumps(dict(
        model='olmo2-1b', source='wikipedia', lang=lang, seed=seed, tag=tag,
        n_hist=300, n_fut=300, k=50, fixed_tokens=48, dtype='bfloat16',
        hist_ids=hist, fut_ids=fut, topk=topk.tolist(), shape=list(M.shape))))
    print('done', tag, flush=True)

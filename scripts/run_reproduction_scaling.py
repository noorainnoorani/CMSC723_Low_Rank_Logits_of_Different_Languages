"""CPU reanalysis of saved OLMo-mix reproduction blocks; no model inference."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from lrm.arrays import load_array
from lrm.checkpoint import atomic_json, spectral_summary
from lrm.config import ROOT
from lrm.reproduction import block_ranges

SIZES = sorted(set(np.rint(np.geomspace(10, 10000, 25)).astype(int).tolist()
                   + [300, 2000, 2500, 5000]))


class ReproductionMatrix:
    """Read-only leading histories and futures, preserving all k columns per future."""
    def __init__(self, blocks, n_hist, n_fut, k):
        self.shape = (n_hist, n_fut * k)
        self.parts = [matrix[:min(b, n_hist) - a, :n_fut * k]
                      for a, b, matrix in blocks if a < n_hist]

    def __getitem__(self, index):
        rows, columns = index
        if rows != slice(None):
            raise ValueError("Expected all history rows")
        return np.concatenate([part[:, columns] for part in self.parts])


def open_completed_blocks(source):
    meta = json.loads((source / 'run.json').read_text())
    blocks = []
    for a, b in block_ranges(meta['n_hist'], meta['block_rows']):
        directory = source / 'blocks' / f'rows{a:05d}-{b:05d}'
        progress = json.loads((directory / 'progress.json').read_text())
        if (progress['shape'] != [b - a, meta['n_fut'], meta['k']]
                or len(progress['done_futures']) != b - a
                or min(progress['done_futures']) < meta['n_fut']):
            raise ValueError(f'Incomplete reproduction block: {directory}')
        matrix = load_array(directory / 'matrix.partial.npy', mmap_mode='r')
        if matrix.shape != (b - a, meta['n_fut'] * meta['k']):
            raise ValueError(f'Unexpected block shape: {directory}')
        blocks.append((a, b, matrix))
    return meta, blocks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=ROOT / 'results/reproduction/olmo1b')
    ap.add_argument('--out', type=Path, default=ROOT / 'results/reproduction_scaling/olmo1b')
    ap.add_argument('--sizes', type=int, nargs='+', default=SIZES)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = ap.parse_args()
    if args.threads < 1:
        ap.error('--threads must be positive')
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'analysis.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Reproduction scaling is already running')
        meta, blocks = open_completed_blocks(args.source)
        sizes = sorted(set(args.sizes))
        if not sizes or min(sizes) < 5 or max(sizes) > meta['n_hist']:
            ap.error('Sizes must lie in [5, saved history count]')
        config = dict(model=meta['model'], model_commit=meta['commit'],
                      source='allenai/olmo-mix-1124', subset='wiki',
                      samples_sha256=meta['samples_sha256'], k=meta['k'],
                      dtype=meta['dtype'], n_hist=meta['n_hist'], n_fut=meta['n_fut'],
                      sizes=sizes, future_rule='min(n_hist, saved_n_fut)',
                      run_sha256=hashlib.sha256((args.source / 'run.json').read_bytes()).hexdigest())
        config_path = args.out / 'config.json'
        if config_path.exists() and json.loads(config_path.read_text()) != config:
            raise ValueError('Saved configuration differs; use a separate --out')
        atomic_json(config_path, config)
        signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        for n in sizes:
            path = args.out / f'n{n}.spectrum.json'
            if path.exists():
                if json.loads(path.read_text())['input_signature'] != signature:
                    raise ValueError(f'Input signature differs: {path}')
                continue
            nf = min(n, meta['n_fut'])
            print(f'{datetime.now(timezone.utc).isoformat()} analyze {n} x ({nf} x {meta["k"]}) '
                  f'on {args.device}, {args.threads} threads', flush=True)
            summary = spectral_summary(ReproductionMatrix(blocks, n, nf, meta['k']),
                                       device=args.device)
            atomic_json(path, dict(**summary, n_hist=n, n_fut=nf, k=meta['k'],
                                  input_signature=signature, source=config['source'],
                                  device=args.device, threads=args.threads))
            print(f'n={n}: alpha={summary["alpha"]:.6f}; '
                  f'centered={summary["alpha_centered"]:.6f}; '
                  f'{summary["seconds"]:.1f}s', flush=True)
        subprocess.run([sys.executable, str(ROOT / 'scripts/report/plot_reproduction_scaling.py'),
                        '--out', str(args.out)], check=True)
        atomic_json(args.out / 'done.json', dict(input_signature=signature,
                    finished_at=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()

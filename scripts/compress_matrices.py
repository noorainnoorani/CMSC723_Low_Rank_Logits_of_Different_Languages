#!/usr/bin/env python3
"""Stream all existing .npy arrays to verified compressed .npz files.

Preview: python3 scripts/compress_matrices.py results
Convert/resume: python3 scripts/compress_matrices.py results --apply --workers 8
No source is removed before its full decompressed SHA-256 matches and is journaled.
"""
import argparse
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from lrm.array_store import compress_npy, sync_directory


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path, nargs='?', default=Path('results'))
    ap.add_argument('--apply', action='store_true')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--journal', type=Path, default=Path('logs/npz-conversion/converted.jsonl'))
    args = ap.parse_args()
    if args.workers < 1:
        ap.error('--workers must be positive')
    root = args.root.resolve()
    sources = sorted((p for p in root.rglob('*.npy') if p.is_file() and not p.is_symlink()
                      and '.npy-cache' not in p.parts),
                     key=lambda p: (p.name == 'matrix.partial.npy', str(p)))
    total = sum(p.stat().st_size for p in sources)
    print(json.dumps(dict(root=str(root),files=len(sources),source_bytes=total,apply=args.apply)), flush=True)
    if not args.apply:
        return
    args.journal.parent.mkdir(parents=True, exist_ok=True)
    with (args.journal.parent / 'conversion.lock').open('a+b') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        stop = threading.Event()
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        signal.signal(signal.SIGINT, lambda *_: stop.set())
        journal_lock = threading.Lock()
        counters = dict(converted=0,source_bytes=0,compressed_bytes=0,skipped=0,errors=0)
        started = time.monotonic()
        with args.journal.open('a') as journal:
            def record(event, values):
                row = dict(values, event=event, at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
                with journal_lock:
                    journal.write(json.dumps(row) + '\n')
                    journal.flush()
                    os.fsync(journal.fileno())
            def convert(source):
                if stop.is_set():
                    return 'stopped', {}
                try:
                    result = compress_npy(source, on_verified=lambda row: record('verified', row))
                    record('converted', result)
                    return 'converted', result
                except BlockingIOError as error:
                    record('busy',dict(source=str(source),error=str(error)))
                    return 'skipped', {}
                except Exception as error:
                    record('error',dict(source=str(source),error=repr(error)))
                    return 'errors', {}
            last = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                for status, result in pool.map(convert, sources):
                    if status=='converted':
                        counters['converted']+=1
                        counters['source_bytes']+=result['source_bytes']
                        counters['compressed_bytes']+=result['compressed_bytes']
                    elif status in counters:
                        counters[status]+=1
                    if time.monotonic()-last>20:
                        print(json.dumps(dict(counters,elapsed_seconds=round(time.monotonic()-started))),flush=True)
                        last=time.monotonic()
        remaining=[str(p) for p in root.rglob('*.npy') if p.is_file() and '.npy-cache' not in p.parts]
        summary=dict(counters,root=str(root),remaining_npy=len(remaining),elapsed_seconds=round(time.monotonic()-started),stopped=stop.is_set())
        summary_path=args.journal.parent/'status.json'
        temp=summary_path.with_suffix('.tmp');temp.write_text(json.dumps(summary,indent=2));os.replace(str(temp),str(summary_path));sync_directory(summary_path.parent)
        print(json.dumps(summary),flush=True)
        if counters['errors'] or remaining:
            raise SystemExit(1)


if __name__=='__main__':
    main()

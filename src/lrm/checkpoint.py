"""Durable, resumable storage for nested history/future matrices.

Data is flushed and fsynced BEFORE the atomic progress-file replacement. An
interrupted commit can therefore require repeated work, but cannot claim cells
whose data was not saved. Writers must hold an external per-run lock.
"""
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def atomic_json(path, value):
    path = Path(path)
    # Flush the temporary file before replacing the destination so partial JSON is never published.
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w") as f:
        json.dump(value, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    sync_directory(path.parent)


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class MatrixCheckpoint:
    def __init__(self, directory, shape, signature, interval=30):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "matrix.partial.npy"
        self.progress_path = self.directory / "progress.json"
        self.shape = tuple(shape)  # histories, futures, tokens per future
        self.signature = signature
        self.interval = interval
        self.last_save = time.monotonic()
        self.started = time.monotonic()
        self.previous_seconds = 0
        # Track the number of consecutively saved futures from the start of each history row.
        self.filled = np.zeros(self.shape[0], dtype=np.int64)
        if self.progress_path.exists():
            state = json.loads(self.progress_path.read_text())
            if state["shape"] != list(self.shape) or state["signature"] != signature:
                raise ValueError("Checkpoint settings/input signature do not match")
            self.filled[:] = state["done_futures"]
            if np.any(self.filled < 0) or np.any(self.filled > self.shape[1]):
                raise ValueError("Invalid saved progress")
            self.previous_seconds = state["active_seconds"]
            if not self.path.exists():
                raise ValueError("Progress exists but matrix data is missing")
        flat_shape = (self.shape[0], self.shape[1] * self.shape[2])
        if self.path.exists():
            self.storage = np.lib.format.open_memmap(self.path, mode="r+")
            if self.storage.shape != flat_shape or self.storage.dtype != np.float32:
                raise ValueError("Checkpoint matrix shape/dtype do not match")
        else:
            self.storage = np.lib.format.open_memmap(
                self.path, mode="w+", dtype=np.float32, shape=flat_shape)
        self.matrix = self.storage.reshape(self.shape)
        self.dirty = True
        self.save(force=True)

    @property
    def pairs(self):
        return int(self.filled.sum())

    def complete(self, n):
        return bool(np.all(self.filled[:n] >= n))

    def write_row(self, history, start, values):
        values = np.asarray(values, dtype=np.float32)
        end = start + len(values)
        if start != self.filled[history] or end > self.shape[1]:
            raise ValueError("Rows must extend the saved contiguous future prefix")
        if values.shape != (end - start, self.shape[2]) or not np.isfinite(values).all():
            raise ValueError("Invalid/non-finite row")
        self.matrix[history, start:end] = values
        self.filled[history] = end
        self.dirty = True
        return self.save()

    def save(self, force=False):
        now = time.monotonic()
        if not self.dirty or (not force and now - self.last_save < self.interval):
            return False
        # Persist matrix data before progress; the reverse order could mark unsaved cells as complete.
        self.matrix.flush()
        with self.path.open("rb") as f:
            os.fsync(f.fileno())
        atomic_json(self.progress_path, dict(
            version=1, shape=list(self.shape), signature=self.signature,
            done_futures=self.filled.tolist(), pairs=self.pairs,
            active_seconds=self.previous_seconds + now - self.started,
            updated_at=datetime.now(timezone.utc).isoformat()))
        self.last_save = time.monotonic()
        self.dirty = False
        return True

    def snapshot(self, path, n):
        """Publish only a fully computed square; partial copies stay .tmp files."""
        if not self.complete(n):
            raise ValueError("Cannot publish an incomplete milestone")
        self.save(force=True)
        path = Path(path)
        tmp = path.with_name(path.name + ".tmp")
        if n == self.shape[0] == self.shape[1]:
            tmp.unlink(missing_ok=True)
            os.link(self.path, tmp)  # immutable full result, no second 20-GB copy
        else:
            dest = np.lib.format.open_memmap(
                tmp, mode="w+", dtype=np.float32, shape=(n, n * self.shape[2]))
            for start in range(0, n, 32):
                end = min(start + 32, n)
                dest[start:end] = self.matrix[start:end, :n].reshape(end - start, -1)
            dest.flush()
            del dest
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
        sync_directory(path.parent)


def spectral_summary(matrix, device="cuda", block_columns=4096):
    """Full spectra via float64 Gram matrix, using bounded GPU memory.

    All singular values are recovered (not a truncated/randomized SVD). The
    centered Gram matrix is H G H. Round-off-scale negative eigenvalues are
    clipped; substantial negative eigenvalues abort the analysis.
    """
    import torch
    from .analysis import effective_rank, fit_power_law

    started = time.monotonic()
    n, cols = matrix.shape
    # Accumulate M Mᵀ by column blocks to obtain the spectrum without loading the full matrix onto the GPU.
    gram = torch.zeros((n, n), dtype=torch.float64, device=device)
    with torch.no_grad():
        for start in range(0, cols, block_columns):
            block = torch.tensor(np.array(matrix[:, start:start + block_columns]),
                                 dtype=torch.float64, device=device)
            gram.addmm_(block, block.T)
            del block
        raw_energy = float(gram.diagonal().sum())
        mean = gram.mean(0)
        # Apply centering along the history axis directly to the Gram matrix (H G H).
        centered = gram - mean[None, :] - mean[:, None] + mean.mean()
        centered_energy = float(centered.diagonal().sum())
        out = dict(shape=[n, cols], method="full float64 Gram eigenspectrum",
                   centered_energy_fraction=centered_energy / raw_energy)
        for suffix, g in (("", gram), ("_centered", centered)):
            eigenvalues = torch.linalg.eigvalsh(g).cpu().numpy()
            tolerance = 100 * n * np.finfo(np.float64).eps * max(1., eigenvalues[-1])
            if eigenvalues[0] < -tolerance:
                raise ValueError("Gram matrix is not numerically positive semidefinite")
            s = np.sqrt(np.maximum(eigenvalues[::-1], 0)) / np.sqrt(n * cols)
            # One centered singular value is zero by construction; the standard
            # alpha fit excludes the last singular value, as in analysis.py.
            if np.any(s[1:-1] <= 0):
                raise ValueError("Spectrum has zeros inside the alpha fitting range")
            alpha, beta, _ = fit_power_law(s)
            out["alpha" + suffix] = float(alpha)
            out["beta" + suffix] = float(beta)
            out["eff_rank" + suffix] = effective_rank(s)
            out["sv" + suffix] = s.tolist()
        out["seconds"] = time.monotonic() - started
    return out

"""Compressed single-array storage with legacy NPY and mmap compatibility."""
import os
from pathlib import Path
import shutil
import stat
import tempfile
import zipfile

import numpy as np

from .array_store import array_lock, array_member, sync_directory


def _paths(path):
    path = Path(path)
    if path.suffix in ('.npy', '.npz'):
        return path.with_suffix('.npy'), path.with_suffix('.npz')
    return Path(str(path) + '.npy'), Path(str(path) + '.npz')


def array_path(path):
    """A working NPY takes priority; otherwise use the compressed archive."""
    plain, compressed = _paths(path)
    return plain if plain.exists() else compressed


def array_exists(path):
    return array_path(path).is_file()


def array_files(directory, pattern='*.npy'):
    """Enumerate each logical array once, including both storage formats."""
    if not pattern.endswith(('.npy', '.npz')):
        raise ValueError('Array glob must end with .npy or .npz')
    paths = {}
    for extension in ('.npz', '.npy'):
        for path in Path(directory).glob(pattern[:-4] + extension):
            if path.is_file():
                paths[str(path.with_suffix(''))] = path
    return [paths[key] for key in sorted(paths)]


def _extract(archive_path, output):
    with zipfile.ZipFile(archive_path) as archive:
        with archive.open(array_member(archive)) as source:
            shutil.copyfileobj(source, output, 8 * 1024 * 1024)


def load_array(path, mmap_mode=None):
    """Load NPY/NPZ; retry a concurrent archive/materialization transition."""
    for attempt in range(3):
        actual = array_path(path)
        try:
            return _load_array_path(actual, mmap_mode)
        except FileNotFoundError:
            if attempt == 2 or array_path(path) == actual:
                raise


def _load_array_path(actual, mmap_mode):
    """A temporary mapping stays alive through its last array/view on Linux."""
    if actual.suffix == '.npy':
        return np.load(actual, mmap_mode=mmap_mode, allow_pickle=False)
    if mmap_mode is None:
        with np.load(actual, allow_pickle=False) as archive:
            if len(archive.files) != 1:
                raise ValueError('Expected one array: ' + str(actual))
            result = archive[archive.files[0]]
            if not isinstance(result, np.ndarray):
                raise ValueError('Expected an array: ' + str(actual))
            return result
    if mmap_mode not in ('r', 'c'):
        raise ValueError('Writable checkpoint access requires materialize_array')
    directory = Path(os.environ.get('LRM_ARRAY_TMPDIR', actual.parent / '.npy-cache'))
    directory.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=actual.stem + '.', suffix='.npy', dir=directory)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'wb') as output:
            _extract(actual, output)
        return np.load(temporary, mmap_mode=mmap_mode, allow_pickle=False)
    finally:
        temporary.unlink(missing_ok=True)


def materialize_array(path, lock_held=False):
    """Restore an archived checkpoint atomically, leaving its archive intact.

    The writer validates the working array before discarding the compressed
    sibling. It must discard that sibling before committing newer progress.
    """
    plain, compressed = _paths(path)
    if not lock_held:
        with array_lock(plain):
            return materialize_array(plain, lock_held=True)
    if plain.exists():
        return plain
    if not compressed.exists():
        return plain
    fd, name = tempfile.mkstemp(prefix='.' + plain.name + '.', suffix='.tmp', dir=plain.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'wb') as output:
            _extract(compressed, output)
            output.flush()
            os.fsync(output.fileno())
        os.chmod(temporary, stat.S_IMODE(compressed.stat().st_mode) | stat.S_IWUSR)
        os.link(temporary, plain)
        sync_directory(plain.parent)
    finally:
        temporary.unlink(missing_ok=True)
    return plain


def discard_archive(path):
    plain, compressed = _paths(path)
    if not plain.is_file():
        raise FileNotFoundError(plain)
    if compressed.exists():
        compressed.unlink()
        sync_directory(plain.parent)


def save_array(path, array):
    """Atomically publish a compressed numeric array, then retire legacy NPY."""
    plain, compressed = _paths(path)
    compressed.parent.mkdir(parents=True, exist_ok=True)
    if np.asanyarray(array).dtype.hasobject:
        raise ValueError('Object arrays are not supported')
    with array_lock(plain):
        fd, name = tempfile.mkstemp(prefix='.' + compressed.name + '.', suffix='.tmp', dir=compressed.parent)
        temporary = Path(name)
        try:
            with os.fdopen(fd, 'wb') as output:
                np.savez_compressed(output, array=array)
                output.flush()
                os.fsync(output.fileno())
            with zipfile.ZipFile(temporary) as archive:
                if archive.testzip() is not None:
                    raise ValueError('Corrupt newly saved archive')
            os.replace(temporary, compressed)
            sync_directory(compressed.parent)
            if plain.exists():
                plain.unlink()
                sync_directory(plain.parent)
        finally:
            temporary.unlink(missing_ok=True)
    return compressed


def remove_array(path):
    """Remove both representations of an explicitly discarded unfinished run."""
    plain, compressed = _paths(path)
    with array_lock(plain):
        plain.unlink(missing_ok=True)
        compressed.unlink(missing_ok=True)

"""Lossless, streaming NPY -> compressed NPZ conversion (stdlib only).

Kept compatible with the HPC's system Python so conversions can run without
loading Torch or NumPy. The sole archive member is an unchanged NPY file.
"""
import contextlib
import fcntl
import hashlib
import os
from pathlib import Path
import stat
import tempfile
import zipfile


def sync_directory(path):
    fd = os.open(str(path), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fingerprint(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def sha256_file(path):
    with Path(path).open('rb') as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
        digest.update(chunk)
    return digest.hexdigest()


def array_member(archive):
    members = archive.infolist()
    if len(members) != 1 or not members[0].filename.endswith('.npy'):
        raise ValueError('Expected one numeric array in NPZ archive')
    return members[0]


def archive_npy_sha256(path):
    with zipfile.ZipFile(str(path)) as archive:
        member = array_member(archive)
        with archive.open(member) as stream:
            return sha256_stream(stream)


@contextlib.contextmanager
def array_lock(path, blocking=True):
    path = Path(path)
    directory = path.parent / '.array-locks'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / (path.stem + '.lock')).open('a+b') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield lock


@contextlib.contextmanager
def legacy_worker_lock(path):
    """Also coordinate with existing inference launchers during migration."""
    path = Path(path)
    lock = None
    if path.name == 'matrix.partial.npy' and path.parent.parent.name == 'blocks':
        lock = path.parent.with_name(path.parent.name + '.lock')
    elif (path.parent / 'worker.lock').exists():
        lock = path.parent / 'worker.lock'
    if lock is None:
        yield
    else:
        with lock.open('a+b') as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield


def assert_no_writer(path):
    """Reject legacy writers which do not yet use array_lock."""
    expected = str(Path(path).resolve())
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            for fd in (proc / 'fd').iterdir():
                try:
                    if os.readlink(str(fd)) != expected:
                        continue
                    flags = next(line.split()[1] for line in
                                 (proc / 'fdinfo' / fd.name).read_text().splitlines()
                                 if line.startswith('flags:'))
                    if int(flags, 8) & os.O_ACCMODE:
                        raise BlockingIOError('Array is open for writing: ' + expected)
                except (FileNotFoundError, PermissionError, ProcessLookupError):
                    pass
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass


def compress_npy(path, delete_source=True, on_verified=None, lock_held=False):
    """Publish a verified NPZ before removing its unchanged NPY source.

    on_verified is called after fsync and before unlink, allowing a durable
    journal to record the original hash even if the process is killed next.
    A pre-existing destination is checked, never silently overwritten.
    """
    path = Path(path)
    if path.suffix != '.npy' or path.is_symlink():
        raise ValueError('Expected a regular .npy source: ' + str(path))
    if not lock_held:
        with legacy_worker_lock(path), array_lock(path, blocking=False):
            return compress_npy(path, delete_source, on_verified, lock_held=True)
    assert_no_writer(path)
    before = path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError('Not a regular file: ' + str(path))
    destination = path.with_suffix('.npz')
    temporary = None
    try:
        if destination.exists():
            original_hash = sha256_file(path)
            if archive_npy_sha256(destination) != original_hash:
                raise ValueError('Existing NPZ differs; source retained: ' + str(destination))
            with zipfile.ZipFile(str(destination)) as archive:
                if array_member(archive).compress_type != zipfile.ZIP_DEFLATED:
                    raise ValueError('Existing NPZ is not compressed: ' + str(destination))
        else:
            fd, name = tempfile.mkstemp(prefix='.' + destination.name + '.', suffix='.tmp', dir=str(path.parent))
            temporary = Path(name)
            digest = hashlib.sha256()
            with os.fdopen(fd, 'w+b') as output:
                with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED,
                                     allowZip64=True) as archive:
                    with archive.open('array.npy', 'w', force_zip64=True) as target, path.open('rb') as source:
                        if source.read(6) != b'\x93NUMPY':
                            raise ValueError('Invalid NPY magic: ' + str(path))
                        source.seek(0)
                        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b''):
                            digest.update(chunk)
                            target.write(chunk)
                output.flush()
                os.fsync(output.fileno())
            original_hash = digest.hexdigest()
            if archive_npy_sha256(temporary) != original_hash:
                raise ValueError('Compressed roundtrip hash mismatch: ' + str(path))
            if fingerprint(path.stat()) != fingerprint(before):
                raise RuntimeError('Source changed during compression: ' + str(path))
            os.chmod(str(temporary), stat.S_IMODE(before.st_mode))
            # Link is an atomic no-overwrite publication; the temporary link is removed below.
            os.link(str(temporary), str(destination))
            sync_directory(path.parent)
        if fingerprint(path.stat()) != fingerprint(before):
            raise RuntimeError('Source changed; retained: ' + str(path))
        assert_no_writer(path)
        record = dict(source=str(path), destination=str(destination),
                      source_bytes=before.st_size, compressed_bytes=destination.stat().st_size,
                      source_sha256=original_hash, archive_sha256=sha256_file(destination))
        if on_verified is not None:
            on_verified(record)
        if delete_source:
            # Recheck after the journal callback, which may take time or fail.
            if fingerprint(path.stat()) != fingerprint(before):
                raise RuntimeError('Source changed before unlink: ' + str(path))
            path.unlink()
            sync_directory(path.parent)
        record['source_deleted'] = delete_source
        return record
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()

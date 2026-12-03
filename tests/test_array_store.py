import hashlib
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from lrm.array_store import array_lock, compress_npy, legacy_worker_lock


class CompressionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'matrix.npy'
        self.array = np.arange(120, dtype=np.float32).reshape(6, 20)
        np.save(self.path, self.array)
        self.original = self.path.read_bytes()

    def test_lossless_numpy_archive_and_durable_before_delete_callback(self):
        records = []
        def verified(row):
            self.assertTrue(self.path.exists())
            self.assertTrue(self.path.with_suffix('.npz').exists())
            records.append(row)
        result = compress_npy(self.path, on_verified=verified)
        self.assertFalse(self.path.exists())
        self.assertEqual(result['source_sha256'], hashlib.sha256(self.original).hexdigest())
        self.assertEqual(len(records), 1)
        with np.load(self.path.with_suffix('.npz'), allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['array'], self.array)
        with zipfile.ZipFile(self.path.with_suffix('.npz')) as saved:
            self.assertEqual(saved.read('array.npy'), self.original)
            self.assertEqual(saved.infolist()[0].compress_type, zipfile.ZIP_DEFLATED)

    def test_failed_journal_keeps_source_and_resume_validates_existing_archive(self):
        def fail(_):
            raise OSError('journal unavailable')
        with self.assertRaisesRegex(OSError, 'journal'):
            compress_npy(self.path, on_verified=fail)
        self.assertEqual(self.path.read_bytes(), self.original)
        self.assertTrue(self.path.with_suffix('.npz').exists())
        compress_npy(self.path)
        self.assertFalse(self.path.exists())

    def test_conflicting_archive_never_overwritten(self):
        destination = self.path.with_suffix('.npz')
        np.savez_compressed(destination, array=self.array + 1)
        before = destination.read_bytes()
        with self.assertRaisesRegex(ValueError, 'differs'):
            compress_npy(self.path)
        self.assertEqual(destination.read_bytes(), before)
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_changed_source_is_not_unlinked(self):
        def change(_):
            with self.path.open('ab') as stream:
                stream.write(b'new bytes')
        with self.assertRaisesRegex(RuntimeError, 'changed before unlink'):
            compress_npy(self.path, on_verified=change)
        self.assertEqual(self.path.read_bytes(), self.original + b'new bytes')
        with zipfile.ZipFile(self.path.with_suffix('.npz')) as archive:
            self.assertEqual(archive.read('array.npy'), self.original)

    def test_array_writer_lock_prevents_conversion(self):
        with array_lock(self.path):
            with self.assertRaises(BlockingIOError):
                compress_npy(self.path)
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_existing_inference_block_lock_prevents_conversion(self):
        block = Path(self.temp.name) / 'blocks' / 'rows00000-00006'
        block.mkdir(parents=True)
        source = block / 'matrix.partial.npy'
        source.write_bytes(self.original)
        with legacy_worker_lock(source):
            with self.assertRaises(BlockingIOError):
                compress_npy(source)
        self.assertEqual(source.read_bytes(), self.original)

    def test_invalid_npy_preserved(self):
        self.path.write_bytes(b'not a numpy file')
        with self.assertRaisesRegex(ValueError, 'magic'):
            compress_npy(self.path)
        self.assertEqual(self.path.read_bytes(), b'not a numpy file')
        self.assertFalse(self.path.with_suffix('.npz').exists())


if __name__ == '__main__':
    unittest.main()

import gc
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from lrm.arrays import array_exists, array_files, array_path, discard_archive, load_array, materialize_array, save_array
from lrm.array_store import compress_npy
from lrm.checkpoint import MatrixCheckpoint


class ArrayIOTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / 'qwen3-0.6b_en.npy'
        self.data = np.arange(48, dtype=np.float32).reshape(6, 8)

    def test_compressed_default_and_legacy_loading_and_deduplicated_glob(self):
        archive = save_array(self.path, self.data)
        self.assertEqual(archive.name, 'qwen3-0.6b_en.npz')
        self.assertFalse(self.path.exists())
        self.assertTrue(array_exists(self.path))
        np.testing.assert_array_equal(load_array(self.path), self.data)
        with zipfile.ZipFile(archive) as z:
            self.assertEqual(z.infolist()[0].compress_type, zipfile.ZIP_DEFLATED)
        np.save(self.path, self.data + 3)
        self.assertEqual(array_path(archive), self.path)
        self.assertEqual(array_files(self.root), [self.path])
        np.testing.assert_array_equal(load_array(archive), self.data + 3)

    def test_mapped_archive_views_remain_valid_without_persistent_extraction(self):
        archive = save_array(self.path, self.data)
        before = archive.read_bytes()
        mapped = load_array(self.path, mmap_mode='r')
        self.assertIsInstance(mapped, np.memmap)
        self.assertFalse(mapped.flags.writeable)
        view = mapped[1:4, 2:6]
        del mapped
        gc.collect()
        np.testing.assert_array_equal(view, self.data[1:4, 2:6])
        self.assertEqual(list((self.root / '.npy-cache').iterdir()), [])
        self.assertFalse(self.path.exists())
        self.assertEqual(archive.read_bytes(), before)

    def test_copy_on_write_does_not_modify_compressed_master(self):
        save_array(self.path, self.data)
        mapped = load_array(self.path, mmap_mode='c')
        mapped[0] = 99
        np.testing.assert_array_equal(load_array(self.path), self.data)
        with self.assertRaisesRegex(ValueError, 'materialize'):
            load_array(self.path, mmap_mode='r+')

    def test_failed_atomic_save_preserves_both_old_representations(self):
        archive = save_array(self.path, self.data)
        np.save(self.path, self.data)
        before = archive.read_bytes()
        def fail(output, **_):
            output.write(b'incomplete zip')
            raise OSError('disk full')
        with patch('lrm.arrays.np.savez_compressed', side_effect=fail):
            with self.assertRaises(OSError):
                save_array(self.path, self.data + 1)
        self.assertEqual(archive.read_bytes(), before)
        np.testing.assert_array_equal(load_array(self.path), self.data)
        self.assertEqual(list(self.root.glob('*.tmp')), [])

    def test_multiple_array_spectra_are_not_mistaken_for_a_matrix(self):
        np.savez_compressed(self.path.with_suffix('.npz'), sv=self.data, sv_centered=self.data)
        with self.assertRaisesRegex(ValueError, 'one array'):
            load_array(self.path)

    def test_old_single_array_archive_key_is_supported(self):
        np.savez_compressed(self.path.with_suffix('.npz'), self.data)
        np.testing.assert_array_equal(load_array(self.path, mmap_mode='r'), self.data)

    def test_read_retries_if_converter_removes_selected_npy(self):
        np.save(self.path, self.data)
        original_load = np.load
        calls = []
        def race(path, **kwargs):
            calls.append(Path(path).suffix)
            if len(calls) == 1:
                compress_npy(self.path)
                raise FileNotFoundError(path)
            return original_load(path, **kwargs)
        with patch('lrm.arrays.np.load', side_effect=race):
            np.testing.assert_array_equal(load_array(self.path), self.data)
        self.assertEqual(calls, ['.npy', '.npz'])

    def test_read_retries_if_writer_materializes_selected_npz(self):
        save_array(self.path, self.data)
        original_load = np.load
        calls = []
        def race(path, **kwargs):
            calls.append(Path(path).suffix)
            if len(calls) == 1:
                materialize_array(self.path)
                discard_archive(self.path)
                raise FileNotFoundError(path)
            return original_load(path, **kwargs)
        with patch('lrm.arrays.np.load', side_effect=race):
            np.testing.assert_array_equal(load_array(self.path), self.data)
        self.assertEqual(calls, ['.npz', '.npy'])


class CompressedCheckpointTests(unittest.TestCase):
    def test_background_commit_finishes_before_compression(self):
        import importlib.util
        import threading
        spec = importlib.util.spec_from_file_location('reproduction_writer',
                    Path(__file__).resolve().parents[1] / 'scripts/run_reproduction.py')
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        with tempfile.TemporaryDirectory() as tmp:
            c = runner.BackgroundCheckpoint(tmp, (2, 2, 1), 'inputs', interval=0)
            started, release, finished = threading.Event(), threading.Event(), threading.Event()
            errors = []
            original_commit = c._commit
            def delayed(filled):
                started.set()
                release.wait(5)
                original_commit(filled)
            def close():
                try:
                    c.close()
                except BaseException as error:
                    errors.append(error)
                finally:
                    finished.set()
            with patch.object(c, '_commit', side_effect=delayed):
                c.write_row(0, 0, np.full((2, 1), 5))
                self.assertTrue(started.wait(2))
                c.write_row(1, 0, np.full((2, 1), 8))
                closing = threading.Thread(target=close)
                closing.start()
                try:
                    self.assertFalse(finished.wait(.05))
                    self.assertFalse((Path(tmp) / 'matrix.partial.npz').exists())
                finally:
                    release.set()
                    closing.join(5)
            self.assertTrue(finished.is_set())
            self.assertEqual(errors, [])
            np.testing.assert_array_equal(load_array(Path(tmp) / 'matrix.partial.npz'), [[5, 5], [8, 8]])

    def test_close_resume_and_signature_failure_leave_correct_representation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = MatrixCheckpoint(root, (3, 3, 2), 'inputs')
            c.write_row(0, 0, np.full((3, 2), 7))
            c.close()
            archive = root / 'matrix.partial.npz'
            self.assertTrue(archive.exists())
            self.assertFalse((root / 'matrix.partial.npy').exists())
            before = archive.read_bytes()
            with self.assertRaisesRegex(ValueError, 'signature'):
                MatrixCheckpoint(root, (3, 3, 2), 'other-inputs')
            self.assertEqual(archive.read_bytes(), before)
            self.assertFalse((root / 'matrix.partial.npy').exists())
            resumed = MatrixCheckpoint(root, (3, 3, 2), 'inputs')
            self.assertEqual(resumed.filled.tolist(), [3, 0, 0])
            self.assertFalse(archive.exists())
            with self.assertRaises(BlockingIOError):
                MatrixCheckpoint(root, (3, 3, 2), 'inputs')
            resumed.write_row(1, 0, np.full((3, 2), 9))
            resumed.close()
            np.testing.assert_array_equal(load_array(archive)[:2], np.repeat([[7], [9]], 6, axis=1))

    def test_kill_after_archive_resume_cannot_fall_back_to_stale_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = MatrixCheckpoint(tmp, (3, 3, 2), 'inputs')
            c.write_row(0, 0, np.full((3, 2), 7))
            c.close()
            code = '''
import os,signal,sys,numpy as np
from lrm.checkpoint import MatrixCheckpoint
c=MatrixCheckpoint(sys.argv[1],(3,3,2),'inputs',interval=3600)
c.write_row(1,0,np.full((3,2),9));c.save(force=True)
c.write_row(2,0,np.full((3,2),99))
os.kill(os.getpid(),signal.SIGKILL)
'''
            child = subprocess.run([sys.executable, '-c', code, tmp])
            self.assertEqual(child.returncode, -9)
            self.assertFalse((Path(tmp) / 'matrix.partial.npz').exists())
            resumed = MatrixCheckpoint(tmp, (3, 3, 2), 'inputs')
            self.assertEqual(resumed.filled.tolist(), [3, 3, 0])
            resumed.write_row(2, 0, np.full((3, 2), 8))
            resumed.close()
            np.testing.assert_array_equal(load_array(Path(tmp)/'matrix.partial.npz'),
                                          np.repeat([[7], [9], [8]], 6, axis=1))

    def test_failed_close_retains_working_data_and_releases_writer_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = MatrixCheckpoint(tmp, (2, 2, 1), 'inputs')
            c.write_row(0, 0, np.full((2, 1), 5))
            with patch('lrm.checkpoint.compress_npy', side_effect=OSError('no space')):
                with self.assertRaises(OSError):
                    c.close()
            self.assertTrue((Path(tmp) / 'matrix.partial.npy').exists())
            resumed = MatrixCheckpoint(tmp, (2, 2, 1), 'inputs')
            self.assertEqual(resumed.filled.tolist(), [2, 0])
            np.testing.assert_array_equal(resumed.matrix[0], 5)
            resumed.close()


if __name__ == '__main__':
    unittest.main()

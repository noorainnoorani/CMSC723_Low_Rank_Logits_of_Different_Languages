"""Exercise actual abrupt exits, resume invariants, and Gram spectra on CPU."""
import importlib.util
import gzip
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from lrm.analysis import fit_power_law, fit_power_law_centered, normalized_sv
from lrm.checkpoint import MatrixCheckpoint, spectral_summary
from lrm.arrays import load_array, save_array

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("checkpointed_runner", ROOT / "scripts/run_checkpointed_scale.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class CheckpointTests(unittest.TestCase):
    def test_stopping_point_does_not_compute_reserved_larger_size(self):
        args = SimpleNamespace(sizes=[5000], max_n=10000,
                               milestones=[300, 500, 1000, 2000, 3000])
        self.assertEqual(runner.reserved_size(args), 10000)
        self.assertEqual(runner.nested_sizes(args, 5000), [300, 500, 1000, 2000, 3000, 5000])
        self.assertNotIn(10000, runner.nested_sizes(args, 5000))

    def test_impossible_article_budget_is_rejected_before_download(self):
        args = SimpleNamespace(model="olmo2-1b", sizes=[5000, 10000], seed=0, k=50)
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "extended_pool") as download:
            with self.assertRaisesRegex(ValueError, "only 11,994 articles"):
                runner.prepare_manifest(args, "km", Path(tmp))
            download.assert_not_called()

    def test_sigkill_retains_committed_progress_and_recomputes_uncommitted_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = """
import os, signal, sys, numpy as np
from lrm.checkpoint import MatrixCheckpoint
c = MatrixCheckpoint(sys.argv[1], (3, 3, 2), 'same-inputs', interval=3600)
c.write_row(0, 0, np.full((3, 2), 7))
c.save(force=True)
c.write_row(1, 0, np.full((3, 2), 99))
os.kill(os.getpid(), signal.SIGKILL)
"""
            child = subprocess.run([sys.executable, "-c", code, tmp])
            self.assertEqual(child.returncode, -signal.SIGKILL)
            resumed = MatrixCheckpoint(tmp, (3, 3, 2), "same-inputs")
            self.assertEqual(resumed.filled.tolist(), [3, 0, 0])
            np.testing.assert_array_equal(resumed.matrix[0], 7)
            resumed.write_row(1, 0, np.full((3, 2), 8))
            resumed.write_row(2, 0, np.full((3, 2), 9))
            resumed.save(force=True)
            output = Path(tmp) / "full.npy"
            resumed.snapshot(output, 3)
            actual = load_array(output)
            self.assertEqual(actual.shape, (3, 6))
            np.testing.assert_array_equal(actual, np.repeat([[7], [8], [9]], 6, axis=1))

    def test_partial_snapshot_and_signature_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = MatrixCheckpoint(tmp, (4, 4, 2), "a")
            with self.assertRaises(ValueError):
                c.snapshot(Path(tmp) / "n2.npy", 2)
            for hi in range(2):
                c.write_row(hi, 0, np.arange(4).reshape(2, 2) + hi * 10)
            output = Path(tmp) / "n2.npy"
            c.snapshot(output, 2)
            np.testing.assert_array_equal(load_array(output), [[0, 1, 2, 3], [10, 11, 12, 13]])
            c.write_row(0, 2, np.full((2, 2), 99))
            np.testing.assert_array_equal(load_array(output), [[0, 1, 2, 3], [10, 11, 12, 13]])
            c.close()
            with self.assertRaises(ValueError):
                MatrixCheckpoint(tmp, (4, 4, 2), "different-inputs")
            with self.assertRaises(ValueError):
                c.write_row(1, 0, np.ones((1, 2)))

    def test_interrupted_atomic_snapshot_is_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = MatrixCheckpoint(tmp, (3, 3, 2), "a")
            for hi in range(2):
                c.write_row(hi, 0, np.full((2, 2), hi + 1))
            output = Path(tmp) / "n2.npy"
            output.with_name("n2.npy.tmp").write_bytes(b"interrupted previous copy")
            c.snapshot(output, 2)
            np.testing.assert_array_equal(load_array(output), [[1] * 4, [2] * 4])

    def test_batched_inference_and_nested_resume_equal_direct_outputs(self):
        class FakeLM:
            device = "cpu"
            prefix = [10]
            def centered_logits_shared_prefix(self, prefix, conts):
                return torch.tensor([[sum(prefix) + 3 * sum(c) + z for z in range(6)]
                                     for c in conts], dtype=torch.float32)
        hist = [[1], [2, 3], [4], [5, 6]]
        fut = [[1, 2, 3], [2], [3, 4], [4]]
        topk = np.array([[5, 1], [2, 0], [3, 4], [1, 5]])
        args = SimpleNamespace(k=2, chunk_tokens=20, max_chunk=2)
        with tempfile.TemporaryDirectory() as tmp:
            c = MatrixCheckpoint(tmp, (4, 4, 2), "fixed", interval=0)
            self.assertTrue(runner.fill_to(c, FakeLM(), hist, fut, topk, 2, args, [False]))
            c.close()
            c = MatrixCheckpoint(tmp, (4, 4, 2), "fixed", interval=0)
            self.assertTrue(runner.fill_to(c, FakeLM(), hist, fut, topk, 4, args, [False]))
            expected = np.array([[[10 + sum(h) + 3 * sum(f) + z for z in topk[j]]
                                  for j, f in enumerate(fut)] for h in hist])
            np.testing.assert_array_equal(c.matrix, expected)

    def test_gram_spectra_agree_with_direct_svd(self):
        torch.set_num_threads(2)
        rng = np.random.default_rng(7)
        matrix = rng.normal(size=(24, 65)) + rng.normal(size=(1, 65)) * 4
        summary = spectral_summary(matrix, device="cpu", block_columns=13)
        for suffix, m in (("", matrix), ("_centered", matrix - matrix.mean(0))):
            expected = normalized_sv(m)
            # Centering produces one exact zero; its Gram recovery has round-off.
            np.testing.assert_allclose(summary["sv" + suffix][:-1], expected[:-1], rtol=1e-10)
            fit = fit_power_law_centered if suffix else fit_power_law
            self.assertAlmostEqual(summary["alpha" + suffix], fit(expected)[0], places=10)
        expected_fraction = np.linalg.norm(matrix - matrix.mean(0)) ** 2 / np.linalg.norm(matrix) ** 2
        self.assertAlmostEqual(summary["centered_energy_fraction"], expected_fraction, places=12)

    def test_sampler_matches_existing_token_window_rule(self):
        from lrm.data import wikipedia_token_histories_futures
        texts = [f"article {i} " + "abcdefghij " * 80 for i in range(120)]
        class Tokenizer:
            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": [ord(c) for c in text]}
        tok = Tokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            pool = Path(tmp) / "pool.gz"
            with gzip.open(pool, "wt") as f:
                for t in texts:
                    f.write(json.dumps(t) + "\n")
            actual = runner.sample_ids(pool, tok, 12, 0)
            with patch("lrm.data.iter_wikipedia", return_value=iter(texts)):
                expected = wikipedia_token_histories_futures(
                    "en", lambda t: tok(t)["input_ids"], 12, 12, 12, 48, seed=0)
            self.assertEqual(actual, expected)

    def test_worker_publishes_nested_results_and_resumes_without_new_inference(self):
        class FakeLM:
            device = "cpu"
            prefix = [10]
            calls = 0
            def centered_logits_shared_prefix(self, prefix, conts):
                self.calls += 1
                return torch.tensor(np.stack([
                    np.random.default_rng(sum(prefix) * 1000 + sum(c)).normal(size=6)
                    for c in conts]), dtype=torch.float32)
        fake = FakeLM()
        config = dict(model="olmo2-1b", lang="en", max_n=6, seed=0,
                      k=2, units="tokens", l_min=12, l_max=48, dtype="bfloat16")
        args = SimpleNamespace(**{k: config[k] for k in ("model", "seed", "k")},
                               sizes=[4], max_n=6, milestones=[2, 3],
                               checkpoint_seconds=30, compile=False,
                               chunk_tokens=20, max_chunk=2)
        manifest = dict(config=config, hist_ids=[[1], [2], [3], [4], [5], [6]],
                        fut_ids=[[7], [8], [9], [10], [11], [12]])
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            from lrm.checkpoint import atomic_json
            atomic_json(directory / "samples.json", manifest)
            save_array(directory / "topk.npz", np.array([[0, 1]] * 6))
            with patch.object(runner, "LM", return_value=fake), \
                 patch.object(torch.cuda, "get_device_name", return_value="test CPU"), \
                 patch.object(runner, "spectral_summary", side_effect=lambda m: spectral_summary(m, device="cpu")):
                loaded = [None]
                self.assertTrue(runner.run_target(args, "en", 2, directory, [False], loaded))
                first = load_array(directory / "n2.npy").copy()
                self.assertTrue(runner.run_target(args, "en", 4, directory, [False], loaded))
                full = load_array(directory / "n4.npy")
                np.testing.assert_array_equal(full[:2, :4], first)
                for n in (2, 4):
                    self.assertTrue((directory / f"n{n}.done.json").exists())
                    self.assertTrue((directory / f"n{n}.meta.json").exists())
                    self.assertTrue((directory / f"n{n}.spectrum.json").exists())
                calls = fake.calls
                self.assertTrue(runner.run_target(args, "en", 4, directory, [False], loaded))
                self.assertEqual(fake.calls, calls)
                # Extend the stopping point without changing input signature,
                # resampling, or recomputing the completed 4x4 block.
                args.sizes = [6]
                self.assertTrue(runner.run_target(args, "en", 6, directory, [False], loaded))
                extended = load_array(directory / "n6.npy")
                self.assertEqual(extended.shape, (6, 12))
                np.testing.assert_array_equal(extended[:4, :8], full)
                self.assertTrue((directory / "n6.done.json").exists())


if __name__ == "__main__":
    unittest.main()

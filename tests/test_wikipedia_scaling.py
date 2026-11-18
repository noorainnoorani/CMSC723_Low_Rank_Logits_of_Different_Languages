"""Nested distributed inference must compute each pair once and preserve columns."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from lrm.analysis import fit_power_law, normalized_sv
from lrm.checkpoint import spectral_summary

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location('wikipedia_scaling', ROOT / 'scripts/run_wikipedia_scaling.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
sys.path.pop(0)


class FakeLM:
    device = 'cpu'
    prefix = [10]
    pairs = 0

    @staticmethod
    def values(prefix, future):
        return np.random.default_rng(sum(prefix) * 1000 + sum(future)).normal(size=7)

    def centered_logits_shared_prefix(self, prefix, futures):
        self.pairs += len(futures)
        return torch.tensor(np.stack([self.values(prefix, f) for f in futures]), dtype=torch.float32)


class WikipediaScalingTests(unittest.TestCase):
    def test_nested_block_stages_equal_direct_without_recomputing_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            args = SimpleNamespace(out=out, max_n=6, block_rows=2, k=2, checkpoint_seconds=0,
                                   chunk_tokens=50, max_chunk=2, worker='cpu-test')
            manifest = dict(hist_ids=[[1], [2, 3], [4], [5], [6], [7]],
                            fut_ids=[[8], [9], [10], [11], [12], [13]])
            topk = torch.tensor([[1, 5], [6, 2], [0, 3], [5, 2], [1, 4], [3, 6]])
            lm = FakeLM()
            for a, b in runner.ranges(6, 2):
                runner.block_dir(out, a, b).mkdir(parents=True)
            for a, b, _ in runner.stage_blocks(out, 3, 6, 2):
                runner.fill_block(args, lm, manifest, topk, 'same', a, b, 3, [False])
            self.assertEqual(lm.pairs, 9)
            self.assertTrue(runner.stage_complete(out, 3, 6, 2))
            self.assertFalse(runner.stage_complete(out, 6, 6, 2))
            small = runner.LeadingMatrix(out, 3, 6, 2, 2)[:, :].copy()
            for a, b, _ in runner.stage_blocks(out, 6, 6, 2):
                runner.fill_block(args, lm, manifest, topk, 'same', a, b, 6, [False])
            self.assertEqual(lm.pairs, 36)
            full_view = runner.LeadingMatrix(out, 6, 6, 2, 2)
            full = full_view[:, :]
            expected = np.array([[lm.values(lm.prefix + h, f)[topk[j].numpy()]
                                  for j, f in enumerate(manifest['fut_ids'])]
                                 for h in manifest['hist_ids']], dtype=np.float32).reshape(6, 12)
            np.testing.assert_array_equal(full, expected)
            np.testing.assert_array_equal(full[:3, :6], small)
            summary = spectral_summary(full_view, device='cpu', block_columns=3)
            sv = normalized_sv(expected)
            np.testing.assert_allclose(summary['sv'], sv, rtol=1e-10, atol=1e-12)
            self.assertAlmostEqual(summary['alpha'], fit_power_law(sv)[0], places=10)
            for a, b, _ in runner.stage_blocks(out, 6, 6, 2):
                runner.fill_block(args, lm, manifest, topk, 'same', a, b, 6, [False])
            self.assertEqual(lm.pairs, 36)

    def test_interrupted_block_is_not_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            args = SimpleNamespace(out=out, max_n=6, k=2, checkpoint_seconds=30,
                                   chunk_tokens=50, max_chunk=2, worker='cpu-test')
            directory = runner.block_dir(out, 0, 2)
            directory.mkdir(parents=True)
            manifest = dict(hist_ids=[[1]] * 6, fut_ids=[[2]] * 6)
            result = runner.fill_block(args, FakeLM(), manifest, torch.tensor([[0, 1]] * 6),
                                       'same', 0, 2, 6, [True])
            self.assertIsNone(result)
            self.assertFalse((directory / 'n6.done.json').exists())
            self.assertEqual(json.loads((directory / 'progress.json').read_text())['pairs'], 0)


if __name__ == '__main__':
    unittest.main()

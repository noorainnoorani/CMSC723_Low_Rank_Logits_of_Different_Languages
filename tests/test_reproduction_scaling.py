"""The CPU comparison uses only complete saved blocks and exact leading submatrices."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('reproduction_scaling', ROOT / 'scripts/run_reproduction_scaling.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class ReproductionScalingTests(unittest.TestCase):
    def test_leading_view_preserves_columns_across_blocks(self):
        matrix = np.arange(7 * 5 * 2).reshape(7, 10)
        blocks = [(0, 3, matrix[:3]), (3, 6, matrix[3:6]), (6, 7, matrix[6:])]
        view = runner.ReproductionMatrix(blocks, 4, 3, 2)
        self.assertEqual(view.shape, (4, 6))
        np.testing.assert_array_equal(view[:, 1:5], matrix[:4, 1:5])
        # The last size can have more histories than retained futures.
        view = runner.ReproductionMatrix(blocks, 7, 5, 2)
        np.testing.assert_array_equal(view[:, :], matrix)

    def test_incomplete_block_is_rejected_before_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            (source / 'run.json').write_text(json.dumps(dict(n_hist=2, n_fut=3, k=2, block_rows=2)))
            block = source / 'blocks/rows00000-00002'
            block.mkdir(parents=True)
            (block / 'progress.json').write_text(json.dumps(dict(shape=[2, 3, 2], done_futures=[3, 2])))
            with self.assertRaisesRegex(ValueError, 'Incomplete reproduction block'):
                runner.open_completed_blocks(source)
            (block / 'progress.json').write_text(json.dumps(dict(shape=[2, 3, 2], done_futures=[3, 3])))
            np.save(block / 'matrix.partial.npy', np.zeros((2, 6), dtype=np.float32))
            _, blocks = runner.open_completed_blocks(source)
            self.assertEqual(len(blocks), 1)
            self.assertFalse(blocks[0][2].flags.writeable)

"""Recorded inputs and mixed-precision logit extraction, without GPU/model downloads."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lrm import reproduction as R
from lrm.model import LM

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("reproduction_runner", ROOT / "scripts/run_reproduction.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class ReproductionTests(unittest.TestCase):
    def test_recorded_checkpoints_and_sample_identity(self):
        for model, commit in R.MODEL_COMMITS.items():
            with self.subTest(model=model):
                meta = json.loads((ROOT / "results/reproduction" / model / "run.json").read_text())
                self.assertEqual(meta["commit"], commit)
        with tempfile.TemporaryDirectory() as tmp, patch.object(R, "OUT", Path(tmp)):
            (R.OUT / "samples.json").write_text(json.dumps({"config": {"n": 10, "seed": 0}}))
            with patch.object(R, "paper_histories_futures") as sample:
                for n, seed in ((20, 0), (10, 1)):
                    with self.assertRaisesRegex(ValueError, "different n/seed"):
                        runner.prepare_samples(SimpleNamespace(n=n, seed=seed))
                sample.assert_not_called()

    def test_resume_pins_commits_and_preserves_existing_signature(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(R, "OUT", Path(tmp)):
            model = "olmo1b-ckpt0"
            meta = json.loads((ROOT / "results/reproduction" / model / "run.json").read_text())
            (R.OUT / "samples.json").write_text("recorded samples")
            meta["samples_sha256"] = hashlib.sha256((R.OUT / "samples.json").read_bytes()).hexdigest()
            d = R.model_dir(model)
            d.mkdir()
            (d / "run.json").write_text(json.dumps(meta))
            topk = np.arange(50).reshape(1, 50)
            np.save(d / "topk.npy", topk)
            args = SimpleNamespace(precision="bf16", k=50, block_rows=250)
            samples = {"histories": ["history"], "futures": ["future"]}
            lm = SimpleNamespace(encode=lambda text: [1], device="cpu")
            with patch.object(runner, "LM", return_value=lm) as load, \
                    patch.object(torch.cuda, "get_device_name", return_value="test"):
                actual = runner.load(model, args, samples)
                self.assertEqual(load.call_args.args[0], f"{meta['repo']}@{meta['commit']}")
                self.assertEqual(load.call_args.kwargs["tokenizer_revision"], R.MODEL_COMMITS["olmo1b"])
                signature = {key: meta[key] for key in ("repo", "revision", "commit", "samples_sha256", "k")}
                expected = hashlib.sha256(json.dumps(signature, sort_keys=True).encode() + topk.tobytes()).hexdigest()
                self.assertEqual(actual.signature, expected)
                load.reset_mock()
                for field, value in (("precision", "fp32"), ("k", 20), ("block_rows", 100)):
                    with self.subTest(field=field), patch.object(args, field, value):
                        with self.assertRaisesRegex(ValueError, "Cannot resume"):
                            runner.load(model, args, samples)
                (R.OUT / "samples.json").write_text("different samples")
                with self.assertRaisesRegex(ValueError, "different inputs"):
                    runner.load(model, args, samples)
                load.assert_not_called()

    def test_autocast_backbone_keeps_output_projection_float32(self):
        lm = LM.__new__(LM)
        lm.device, lm.pad_id, lm.vocab_size = "cpu", 0, 3
        lm.autocast_dtype, lm.softcap, lm.recurrent = torch.bfloat16, None, True
        backbone = torch.nn.Linear(2, 2, bias=False)
        lm.head = torch.nn.Linear(2, 3, bias=False)
        with torch.no_grad():
            backbone.weight.copy_(torch.tensor([[1., 2.], [3., 4.]]))
            lm.head.weight.copy_(torch.tensor([[1., 2.], [2., 0.], [0., 1.]]))
        hidden_dtypes, head_dtypes = [], []

        def base(input_ids, attention_mask, use_cache):
            self.assertFalse(use_cache)
            h = backbone(torch.stack((input_ids, attention_mask), -1).float())
            hidden_dtypes.append(h.dtype)
            return SimpleNamespace(last_hidden_state=h)

        lm.base = base
        handle = lm.head.register_forward_hook(lambda module, inputs, output: head_dtypes.append(output.dtype))
        try:
            logits = lm.centered_logits_shared_prefix([1], [[2], [3, 4]])
            # Last tokens 2 and 4, with attention mask 1: hidden [4, 10] and [6, 16].
            expected = torch.tensor([[24., 8., 10.], [38., 12., 16.]])
            expected -= expected.mean(-1, keepdim=True)
            torch.testing.assert_close(logits, expected)
            self.assertEqual(hidden_dtypes, [torch.bfloat16])
            self.assertEqual(head_dtypes, [torch.float32])
        finally:
            handle.remove()


if __name__ == "__main__":
    unittest.main()

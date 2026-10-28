import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from lrm.weights import prepare_weights, verify_weights


class WeightTests(unittest.TestCase):
    def make_weight(self, path):
        save_file({"weight": torch.arange(12).reshape(3, 4)}, str(path))
        data = path.read_bytes()
        return data, hashlib.sha256(data).hexdigest()

    def test_size_and_hash_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            data, sha = self.make_weight(path)
            self.assertEqual(verify_weights(path, len(data), sha), dict(size=len(data), sha256=sha))
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                verify_weights(path, len(data), "0" * 64)
            with self.assertRaisesRegex(ValueError, "expected"):
                verify_weights(path, len(data) + 1)

    def test_truncated_safetensors_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            data, _ = self.make_weight(path)
            path.write_bytes(data[:-4])
            with self.assertRaises(Exception):
                verify_weights(path)

    def test_broken_download_is_retried_and_verified_cache_is_reused_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, sha = self.make_weight(root / "source.safetensors")
            destination = root / "local_model"
            cache = root / "project_cache"
            info = SimpleNamespace(sha="pinned-commit", siblings=[
                SimpleNamespace(rfilename="model.safetensors", size=len(data),
                                lfs=SimpleNamespace(sha256=sha))])
            def broken_snapshot(**kwargs):
                (destination / "model.safetensors").write_bytes(data[:-4])
            def fixed_download(**kwargs):
                self.assertTrue(kwargs['force_download'])
                self.assertEqual(kwargs['cache_dir'], str(cache))
                (destination / "model.safetensors").write_bytes(data)
            with patch("huggingface_hub.HfApi") as api, \
                 patch("huggingface_hub.snapshot_download", side_effect=broken_snapshot) as snapshot, \
                 patch("huggingface_hub.hf_hub_download", side_effect=fixed_download) as retry:
                api.return_value.model_info.return_value = info
                self.assertEqual(prepare_weights("test/model", destination, cache), destination)
                self.assertEqual(snapshot.call_args.kwargs['cache_dir'], str(cache))
                self.assertEqual(snapshot.call_args.kwargs['revision'], 'pinned-commit')
                retry.assert_called_once()
            marker = json.loads((destination / "model_verified.json").read_text())
            self.assertEqual(marker['files']['model.safetensors']['sha256'], sha)
            with patch("huggingface_hub.HfApi") as api, \
                 patch("huggingface_hub.snapshot_download") as snapshot:
                prepare_weights("test/model", destination, cache, revision="pinned-commit")
                api.assert_not_called()
                snapshot.assert_not_called()


if __name__ == '__main__':
    unittest.main()

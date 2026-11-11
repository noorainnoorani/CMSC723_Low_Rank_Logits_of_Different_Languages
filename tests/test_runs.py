"""Fixed-token seed-variability runs must stay out of the length protocols unless requested."""
import json
from pathlib import Path
import tempfile
import unittest

from lrm.runs import load_runs, protocol


def write(directory, tag, **meta):
    (Path(directory) / f"{tag}.json").write_text(json.dumps(dict(tag=tag, **meta)))


CHAR = dict(model="olmo2-1b", source="wikipedia", lang="en", seed=0, n_hist=300, n_fut=300, k=50,
            l_min=50, l_max=200, hist_tokens=[10], fut_tokens=[10])


def fixed(lang, seed):
    tag = f"wikipedia_olmo2-1b_{lang}_fixed48_H300_F300_k50_s{seed}_bfloat16"
    return tag, dict(model="olmo2-1b", source="wikipedia", lang=lang, seed=seed, n_hist=300, n_fut=300,
                     k=50, fixed_tokens=48, dtype="bfloat16")


class LoadRunsTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        write(self.dir.name, "wikipedia_olmo2-1b_en_chars50-200_H300_F300_k50_s0", **CHAR)
        for lang, seed in [("en", 0), ("ar", 0), ("ar", 1), ("ar", 12)]:
            tag, meta = fixed(lang, seed)
            write(self.dir.name, tag, **meta)

    def tearDown(self):
        self.dir.cleanup()

    def test_fixed_runs_excluded_by_default(self):
        runs = [m for m, _ in load_runs(self.dir.name)]
        self.assertEqual([m["protocol"] for m in runs], ["char (paper)"])

    def test_fixed_seed_filter_and_protocol(self):
        runs = [m for m, _ in load_runs(self.dir.name, fixed_seeds=2)]
        fixed_runs = sorted((m["lang"], m["seed"]) for m in runs if m.get("fixed_tokens"))
        self.assertEqual(fixed_runs, [("ar", 0), ("ar", 1), ("en", 0)])
        for m in runs:
            if m.get("fixed_tokens"):
                self.assertEqual(m["protocol"], "fixed 48 tokens")
                self.assertEqual(m["hist_tokens"], [48] * 300)
        # The fixed English seed-0 run must not collide with the char-protocol English seed-0 run.
        keys = [(m["protocol"], m["lang"], m["seed"]) for m in runs]
        self.assertEqual(len(keys), len(set(keys)))

    def test_protocol_without_filename_hint(self):
        self.assertEqual(protocol(fixed("ko", 0)[1]), "fixed 48 tokens")
        self.assertEqual(protocol(CHAR), "char (paper)")


if __name__ == "__main__":
    unittest.main()

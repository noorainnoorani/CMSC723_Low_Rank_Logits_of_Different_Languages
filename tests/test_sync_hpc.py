"""Exercise matrix protection with real tools and isolated local replicas; never use SSH."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/sync_hpc.sh"
PROTECTED = (
    "results/precision/.array-locks/run.lock",
    "results/precision/.npy-cache/read.npy",
    "results/precision/converted.npz",
    ".artifact-migration/manifests/locations.json",
    "results/source_variants/local/progress.json",
    "data/wikipedia/train.parquet",
    "data/scale_models/model/model.safetensors",
    "results/k_sweep/coverage.npz",
    "results/matrices/run.npy",
    "results/precision/check.npy",
    "results/reproduction/model/blocks/rows00000-00250/matrix.partial.npy",
    "results/reproduction/model/blocks/rows00000-00250/progress.json",
    "results/reproduction/samples.json",
    "results/wikipedia_scaling/model/en/blocks/rows00000-00250/progress.json",
    "results/wikipedia_scaling/model/en/samples.json",
    "results/scale10k/run/matrix.partial.npy",
    "results/scale10k/run/progress.json",
)
# Ordinary analysis output that must sync, including deletions.
SYNCED = ("results/tables/summary.json", "results/summary_cache/run.json")


def options(array):
    # Read the actual production arrays without executing login or synchronization code.
    prefix = SCRIPT.read_text().split("usage()", 1)[0]
    result = subprocess.run(
        ["bash", "-c", prefix + '\nprintf "%s\\0" "${' + array + '[@]}"'],
        capture_output=True, check=True,
    )
    return result.stdout.decode().rstrip("\0").split("\0")


class SyncMatrixProtectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="matrix-sync-test-")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.local = self.base / "local"
        self.remote = self.base / "remote"
        self.local.mkdir()
        self.remote.mkdir()
        self.env = dict(os.environ, UNISON=str(self.base / "archives"))
        Path(self.env["UNISON"]).mkdir()
        for root in (self.local, self.remote):
            (root / "README.md").write_text("project\n")
            for name in (*PROTECTED, *SYNCED):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("original\n")

    def run_tool(self, args):
        result = subprocess.run(args, env=self.env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def clean_local(self):
        for name in PROTECTED:
            (self.local / name).unlink()
        # Also exercise deleting whole matrix/checkpoint directories.
        shutil.rmtree(self.local / "results/matrices")
        shutil.rmtree(self.local / "results/reproduction/model/blocks")
        shutil.rmtree(self.local / "results/scale10k")
        for name in SYNCED:
            (self.local / name).write_text("updated summary\n")

    def assert_protected(self):
        for name in PROTECTED:
            self.assertEqual((self.remote / name).read_text(), "original\n", name)
            self.assertFalse((self.local / name).exists(), name)
        for name in SYNCED:
            self.assertEqual((self.remote / name).read_text(), "updated summary\n", name)

    @unittest.skipUnless(shutil.which("rsync"), "rsync is not installed")
    def test_push_delete_and_pull_preserve_excluded_data(self):
        self.clean_local()
        excludes = options("RSYNC_EXCLUDES")
        self.run_tool(["rsync", "-a", "--delete", *excludes,
                       str(self.local) + "/", str(self.remote) + "/"])
        self.assert_protected()
        self.run_tool(["rsync", "-a", "--delete", *excludes,
                       str(self.remote) + "/", str(self.local) + "/"])
        self.assert_protected()

    @unittest.skipUnless(shutil.which("unison"), "unison is not installed")
    def test_sync_then_resync_after_previously_synced_data_is_deleted_locally(self):
        command = ["unison", str(self.local), str(self.remote),
                   "-batch", "-auto", "-times", "-prefer", "newer", "-log=false"]
        # Establish archives containing the matrices, as the old script would have done.
        self.run_tool(command)
        self.clean_local()
        ignores = options("UNISON_IGNORES")
        self.run_tool([*command, *ignores])
        self.assert_protected()
        self.run_tool([*command, *ignores, "-ignorearchives"])
        self.assert_protected()

    @unittest.skipUnless(shutil.which("unison"), "unison is not installed")
    def test_unison_syncs_normal_json_deletion_while_excluding_matrices(self):
        self.assertNotIn('-nodeletion', SCRIPT.read_text())
        command = ["unison", str(self.local), str(self.remote), "-batch", "-log=false"]
        self.run_tool(command)
        self.clean_local()
        for name in SYNCED:
            (self.local / name).unlink()
        self.run_tool([*command, *options("UNISON_IGNORES")])
        for name in SYNCED:
            self.assertFalse((self.remote / name).exists(), name)
        for name in PROTECTED:
            self.assertEqual((self.remote / name).read_text(), "original\n", name)
            self.assertFalse((self.local / name).exists(), name)


if __name__ == "__main__":
    unittest.main()

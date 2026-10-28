"""Project-local, verified model downloads; never modify the shared HF cache."""
import fcntl
import hashlib
import json
from pathlib import Path

from safetensors import safe_open

from .checkpoint import atomic_json


def verify_weights(path, expected_size=None, expected_sha256=None):
    path = Path(path)
    if expected_size is not None and path.stat().st_size != expected_size:
        raise ValueError(f"{path.name}: size {path.stat().st_size:,}, expected {expected_size:,}")
    with safe_open(path, framework="pt", device="cpu") as tensors:
        if not list(tensors.keys()):
            raise ValueError(f"{path.name}: no tensors")
    # Compute SHA256 in blocks without loading the entire weights file into memory.
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    sha = digest.hexdigest()
    if expected_sha256 is not None and sha != expected_sha256:
        raise ValueError(f"{path.name}: SHA256 mismatch")
    return dict(size=path.stat().st_size, sha256=sha)


def prepare_weights(repo, destination, cache_dir, revision=None):
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    destination, cache_dir = Path(destination), Path(cache_dir)
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / "model_verified.json"
    with (destination / "prepare.lock").open("a+") as lock:
        # Lock the destination so multiple processes cannot update it concurrently.
        fcntl.flock(lock, fcntl.LOCK_EX)
        if marker.exists():
            saved = json.loads(marker.read_text())
            if saved["repo"] != repo or (revision is not None and saved["revision"] != revision):
                raise ValueError("Existing local model is from a different repository/revision")
            try:
                for name, expected in saved["files"].items():
                    verify_weights(destination / name, expected["size"], expected["sha256"])
                print(f"verified local model {destination} revision={saved['revision']}", flush=True)
                return destination
            except Exception as error:
                # A damaged local cache can be repaired without touching any
                # files in the user's shared cache.
                print(f"local model verification failed: {error}; download again", flush=True)
                revision = saved["revision"]

        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
        # Pin the revision so a branch update during download cannot change the selected files.
        pinned = info.sha
        patterns = ["*.json", "*.txt", "*.model", "*.safetensors"]
        print(f"download model {repo}@{pinned} to {destination}", flush=True)
        snapshot_download(repo_id=repo, revision=pinned, local_dir=str(destination),
                          cache_dir=str(cache_dir), allow_patterns=patterns, max_workers=2)
        shards = [f for f in info.siblings if "/" not in f.rfilename and f.rfilename.endswith(".safetensors")]
        if not shards:
            raise ValueError(f"{repo}: no root-level safetensors weights found")
        verified = {}
        for shard in shards:
            name = shard.rfilename
            expected_size = shard.size
            lfs = shard.lfs
            expected_sha = getattr(lfs, "sha256", None) if lfs is not None else None
            if isinstance(lfs, dict):
                expected_sha = lfs.get("sha256")
            for attempt in range(2):
                try:
                    verified[name] = verify_weights(destination / name, expected_size, expected_sha)
                    print(f"verified {name}: {verified[name]['size']:,} bytes SHA256={verified[name]['sha256']}",
                          flush=True)
                    break
                except Exception as error:
                    if attempt:
                        raise
                    print(f"invalid {name}: {error}; force re-download", flush=True)
                    hf_hub_download(repo_id=repo, filename=name, revision=pinned,
                                    local_dir=str(destination), cache_dir=str(cache_dir), force_download=True)
        # Write the reuse marker only after all shards pass verification.
        atomic_json(marker, dict(repo=repo, revision=pinned, files=verified))
        return destination

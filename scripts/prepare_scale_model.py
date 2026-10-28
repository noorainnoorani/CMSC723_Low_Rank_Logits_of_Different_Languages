"""Download/check the long-run model on /export, avoiding the shared AFS cache."""
import argparse
import os
from pathlib import Path

# Set before importing HF libraries. Plain HTTP and the project filesystem
# avoid reusing the truncated files observed in the shared AFS cache.
ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_CACHE"] = str(ROOT / "data" / "hf_scale_cache")

from lrm.model import MODELS
from lrm.weights import prepare_weights

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--worker", default="prepare", help="worker identifier for process monitoring")
ap.add_argument("--model", default="olmo2-1b", choices=list(MODELS))
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--revision")
args = ap.parse_args()
prepare_weights(MODELS[args.model], args.out, ROOT / "data" / "hf_scale_cache", args.revision)

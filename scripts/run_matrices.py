"""Build every matrix of the experiment grid (configs/experiments.yaml), stage by stage.
Finished runs are skipped, so this is safe to re-run.

  uv run python scripts/run_matrices.py                    # all stages
  uv run python scripts/run_matrices.py paper polymath     # selected stages
"""
import argparse

from lrm.config import MATRIX_DIR
from lrm.experiments import STAGES, run_stages

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("stages", nargs="*", choices=list(STAGES), metavar="STAGE", help=f"any of {', '.join(STAGES)} (default: all)")
ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
ap.add_argument("--chunk-tokens", type=int, default=6000)
ap.add_argument("--out", default=str(MATRIX_DIR))
a = ap.parse_args()
run_stages(a.stages or STAGES, dtype=a.dtype, chunk_tokens=a.chunk_tokens, out=a.out)

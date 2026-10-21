"""Build one extended logit matrix L_{M,k}(H, F) and save it as results/matrices/<tag>.{npy,json}.

Example: uv run python scripts/build_matrix.py --model olmo2-1b --lang sw
"""
import argparse

from lrm.config import MATRIX_DIR
from lrm.experiments import build

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", required=True, help="key of lrm.model.MODELS, optionally @revision")
ap.add_argument("--lang", required=True)
ap.add_argument("--source", default="wikipedia", choices=["wikipedia", "polymath"])
ap.add_argument("--n-hist", type=int, default=300)
ap.add_argument("--n-fut", type=int, default=300)
ap.add_argument("--k", type=int, default=50, help="top tokens per future (columns per future)")
ap.add_argument("--l-min", type=int, default=50)
ap.add_argument("--l-max", type=int, default=200)
ap.add_argument("--units", default="chars", choices=["chars", "tokens"],
                help="tokens: l-min/l-max count tokens of the model's tokenizer instead of characters")
ap.add_argument("--match-tokens-to", metavar="LANG",
                help="rescale the character range so the mean token length matches LANG under the paper's "
                     "50-200 char protocol (needs the char-protocol runs of this model)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
ap.add_argument("--chunk-tokens", type=int, default=6000,
                help="token budget per forward pass; lower it on GPUs with less than ~10 GB free")
ap.add_argument("--out", default=str(MATRIX_DIR))
a = ap.parse_args()
build(a.model, a.lang, source=a.source, n_hist=a.n_hist, n_fut=a.n_fut, k=a.k, l_min=a.l_min, l_max=a.l_max,
      units=a.units, match_tokens_to=a.match_tokens_to, seed=a.seed, dtype=a.dtype,
      chunk_tokens=a.chunk_tokens, out=a.out)

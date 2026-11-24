"""Token-window matrices for languages outside the configured grid (e.g. scripts the tokenizer barely covers),
for trained and step-0 checkpoints. Wikipedia is streamed when no local pool exists. Finished runs are skipped.
Output goes to results/tokenization/matrices so the main grid's tables and figures do not pick these runs up;
scripts/report/tokenization.py summarizes them.

  uv run python scripts/run_extra_langs.py --langs my am si lo ha zu so yo ka hy --seeds 0 1 2 3 4
  uv run python scripts/run_extra_langs.py --langs en sw ja zh km te --models olmo2-1b@stage1-step0-tokens0B --seeds 1 2 3 4
"""
import argparse
from pathlib import Path

import torch

from lrm.arrays import array_exists
from lrm.config import CONFIG, RESULTS
from lrm.experiments import build, settings
from lrm.model import LM

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--langs", nargs="+", required=True)
ap.add_argument("--models", nargs="+", default=[CONFIG["models"][0], CONFIG["untrained"]])
ap.add_argument("--seeds", nargs="+", type=int, default=[0])
ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
ap.add_argument("--out", default=str(RESULTS / "tokenization" / "matrices"))
a = ap.parse_args()

window = dict(units="tokens", l_min=CONFIG["token_window"][0], l_max=CONFIG["token_window"][1],
              n_hist=CONFIG["n"], n_fut=CONFIG["n"], k=CONFIG["k"], dtype=a.dtype, out=a.out)
for model in a.models:
    lm = None
    for seed in a.seeds:
        for lang in a.langs:
            if array_exists(Path(a.out) / f"{settings(model, lang, seed=seed, **window)[1]}.npy"):
                continue
            lm = lm or LM(model, dtype=getattr(torch, a.dtype))
            build(model, lang, lm=lm, seed=seed, **window)
    del lm
    torch.cuda.empty_cache()

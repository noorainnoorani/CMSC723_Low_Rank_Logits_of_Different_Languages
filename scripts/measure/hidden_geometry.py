"""Final-layer hidden-state geometry per language (cf. Meyer et al., 2026), on the same Wikipedia
histories used for the logit matrices. Reports mean pairwise cosine similarity, participation ratio,
and the effective rank of the token representation cloud."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from lrm.analysis import effective_rank
from lrm.config import CONFIG, MEASUREMENTS
from lrm.data import wikipedia_histories_futures
from lrm.model import LM

ap = argparse.ArgumentParser()
ap.add_argument("--models", default=",".join(CONFIG["models"]))
ap.add_argument("--langs", default=",".join(CONFIG["wikipedia_langs"]))
ap.add_argument("--n", type=int, default=CONFIG["n"])
ap.add_argument("--max-tokens", type=int, default=20000)
ap.add_argument("--out", default=str(MEASUREMENTS / "hidden_geometry.json"))
ap.add_argument("--device", default="cuda")
ap.add_argument("--untrained", action="store_true",
                help="measure the untrained checkpoint from configs/experiments.yaml instead")
args = ap.parse_args()
if args.untrained:
    args.models = CONFIG["untrained"]
    if args.out == ap.get_default("out"):
        args.out = str(MEASUREMENTS / "hidden_geometry_untrained.json")

texts = {l: wikipedia_histories_futures(l, args.n, args.n, seed=0)[0] for l in args.langs.split(",")}
results = []
for name in args.models.split(","):
    lm = LM(name, device=args.device, dtype=torch.float32)
    for lang, hist in texts.items():
        reps, last = [], []
        with torch.no_grad():
            for h in hist:
                ids = torch.tensor([lm.prefix + lm.encode(h)], device=lm.device)
                hs = lm.base(input_ids=ids).last_hidden_state[0, len(lm.prefix):].double().cpu()
                reps.append(hs); last.append(hs[-1])
        X = torch.cat(reps)[: args.max_tokens].numpy()
        rng = np.random.default_rng(0)
        idx = rng.choice(len(X), size=(min(20000, len(X) * 4), 2))
        Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
        cos = float(np.mean(np.sum(Xn[idx[:, 0]] * Xn[idx[:, 1]], 1)))
        out = dict(model=name, lang=lang, n_tokens=len(X), mean_cos=cos)
        for tag, Y in [("tokens", X), ("last", torch.stack(last).numpy())]:
            s = np.linalg.svd(Y - Y.mean(0), compute_uv=False)
            ev = s ** 2
            out[f"pr_{tag}"] = float(ev.sum() ** 2 / (ev ** 2).sum())  # participation ratio
            out[f"eff_rank_{tag}"] = effective_rank(s)
        print(out, flush=True)
        results.append(out)
    del lm; torch.cuda.empty_cache()
Path(args.out).write_text(json.dumps(results, indent=1))

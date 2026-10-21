"""Model-specific competence per language: next-token loss on the Wikipedia samples (seed 0),
reported per token and per character (bits/char is tokenizer-independent)."""
import argparse, json, math
import numpy as np, torch
from lrm.config import CONFIG, MEASUREMENTS
from lrm.data import wikipedia_histories_futures
from lrm.model import LM

ap = argparse.ArgumentParser()
ap.add_argument("--models", default=",".join(CONFIG["models"]))
ap.add_argument("--langs", default=",".join(CONFIG["wikipedia_langs"]))
ap.add_argument("--device", default="cpu")
args = ap.parse_args()
texts = {}
for l in args.langs.split(","):
    h, f = wikipedia_histories_futures(l, CONFIG["n"], CONFIG["n"], seed=0)
    texts[l] = [a for a in h if len(a) >= 100][:200]
res = []
for name in args.models.split(","):
    lm = LM(name, device=args.device, dtype=torch.float32)
    for l, ts in texts.items():
        nll, ntok, nchar, ent = 0.0, 0, 0, []
        with torch.no_grad():
            for t in ts:
                ids = torch.tensor([lm.prefix + lm.encode(t)], device=lm.device)
                logits = lm.model(input_ids=ids).logits[0, :-1].float()
                logits = logits[:, :lm.vocab_size]
                lp = torch.log_softmax(logits, -1)
                tgt = ids[0, 1:]
                nll += -lp[torch.arange(len(tgt)), tgt].sum().item()
                ent.append((-(lp.exp() * lp).sum(-1)).mean().item())
                ntok += len(tgt); nchar += len(t)
        r = dict(model=name, lang=l, nll_per_token=nll / ntok, bits_per_char=nll / nchar / math.log(2),
                 tokens_per_char=ntok / nchar, mean_entropy=float(np.mean(ent)))
        print(r, flush=True); res.append(r)
    del lm
(MEASUREMENTS / "competence.json").write_text(json.dumps(res, indent=1))

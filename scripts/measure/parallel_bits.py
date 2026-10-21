"""Tokenizer- and script-independent competence: total bits a model needs to encode the same
(parallel) PolyMath question in each language. Lower = the model 'knows' the language better."""
import argparse, json, math
import numpy as np, torch
from lrm.config import CONFIG, MEASUREMENTS
from lrm.data import load_polymath
from lrm.model import LM

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu")
args = ap.parse_args()
langs = CONFIG["polymath_langs"]
qs = {l: load_polymath(l) for l in langs}
ids = sorted(set.intersection(*[set(q) for q in qs.values()]))[::5]  # 100 shared problems
res = []
for name in CONFIG["models"]:
    lm = LM(name, device=args.device, dtype=torch.float32)
    for l in langs:
        bits = []
        with torch.no_grad():
            for i in ids:
                x = torch.tensor([lm.prefix + lm.encode(qs[l][i])], device=lm.device)
                lp = torch.log_softmax(lm.model(input_ids=x).logits[0, :-1, :lm.vocab_size].float(), -1)
                bits.append(-lp[torch.arange(x.shape[1] - 1), x[0, 1:]].sum().item() / math.log(2))
        r = dict(model=name, lang=l, bits_per_question=float(np.mean(bits)), n=len(ids))
        print(r, flush=True); res.append(r)
    del lm
(MEASUREMENTS / "parallel_bits.json").write_text(json.dumps(res, indent=1))

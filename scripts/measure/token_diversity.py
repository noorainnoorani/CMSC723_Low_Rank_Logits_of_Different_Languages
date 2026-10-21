"""Input-side diversity per language: distinct token types among histories and among the final
tokens of futures (the token the next-token prediction conditions on most directly)."""
import json
from transformers import AutoTokenizer
from lrm.config import CONFIG, MEASUREMENTS
from lrm.data import wikipedia_histories_futures
from lrm.model import MODELS

res = []
samples = {l: wikipedia_histories_futures(l, CONFIG["n"], CONFIG["n"], seed=0) for l in CONFIG["wikipedia_langs"]}
for m in CONFIG["models"]:
    tok = AutoTokenizer.from_pretrained(MODELS[m])
    for l, (h, f) in samples.items():
        H = [tok(x, add_special_tokens=False)["input_ids"] for x in h]
        F = [tok(x, add_special_tokens=False)["input_ids"] for x in f]
        all_ids = [t for s in H + F for t in s]
        # tokens that decode to an incomplete UTF-8 character (byte-fallback pieces)
        partial = sum("\ufffd" in tok.decode([t]) for t in set(all_ids)) / len(set(all_ids))
        r = dict(model=m, lang=l, types=len(set(all_ids)), type_token_ratio=len(set(all_ids)) / len(all_ids),
                 distinct_future_last=len({x[-1] for x in F if x}), partial_char_type_frac=partial)
        print(r); res.append(r)
(MEASUREMENTS / "token_diversity.json").write_text(json.dumps(res, indent=1))

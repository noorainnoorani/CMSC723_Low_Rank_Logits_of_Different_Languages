"""Tokenizer statistics per language on the seed-0 n=300 character-protocol Wikipedia samples
(histories and futures): tokens per character, UTF-8 bytes per token, distinct token types, the
share of tokens that are partial UTF-8 byte sequences (decode alone to U+FFFD), the entropy of the
token-frequency distribution (bits; 2**H is the effective number of token types), and the gzip ratio
of the texts (compressed / raw UTF-8 bytes; lower = more repetitive text, independent of tokenizer)."""
import argparse, gzip, json
from collections import Counter
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer
from lrm.config import CONFIG, MEASUREMENTS
from lrm.data import wikipedia_histories_futures
from lrm.model import MODELS

ap = argparse.ArgumentParser()
ap.add_argument("--models", default=",".join(CONFIG["models"]))
ap.add_argument("--langs", default=",".join(CONFIG["wikipedia_langs"]))
ap.add_argument("--out", default=str(MEASUREMENTS / "tokenizer_stats.json"))
args = ap.parse_args()

texts = {l: sum(wikipedia_histories_futures(l, CONFIG["n"], CONFIG["n"], 50, 200, seed=0), [])
         for l in args.langs.split(",")}
rows = []
for name in args.models.split(","):
    tok = AutoTokenizer.from_pretrained(MODELS[name])
    for lang, tt in texts.items():
        ids = [i for t in tt for i in tok(t, add_special_tokens=False)["input_ids"]]
        frag = {i for i in set(ids) if "�" in tok.decode([i])}  # token types that are not whole characters
        p = np.array(list(Counter(ids).values())) / len(ids)
        entropy = float(-(p * np.log2(p)).sum())
        raw = "\n".join(tt).encode()
        row = dict(model=name, lang=lang, vocab_size=len(tok), n_texts=len(tt), n_tokens=len(ids),
                   tokens_per_char=len(ids) / sum(map(len, tt)),
                   bytes_per_token=sum(len(t.encode()) for t in tt) / len(ids),
                   token_types=len(set(ids)), byte_fragment_types=len(frag),
                   byte_fragment_share=sum(i in frag for i in ids) / len(ids),
                   token_entropy_bits=entropy, effective_token_types=2 ** entropy,
                   gzip_ratio=len(gzip.compress(raw, 9)) / len(raw))
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
        rows.append(row)
Path(args.out).write_text(json.dumps(rows, indent=1))

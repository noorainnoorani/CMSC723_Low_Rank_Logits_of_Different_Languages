"""Download model weights and cache the exact text used by the experiments under data/.

  data/wikipedia/<date>.<lang>.seed<s>.jsonl.gz   first --pool articles of the seeded streaming shuffle
  data/polymath/<lang>/<level>.parquet           PolyMath questions

Model weights go to the Hugging Face cache (~/.cache/huggingface). Everything is skipped if present.
"""
import argparse, gzip, json
from itertools import islice
from huggingface_hub import snapshot_download
from lrm.data import POLYMATH_DIR, stream_wikipedia, wikipedia_pool_path
from lrm.config import CONFIG as CFG
from lrm.model import MODELS

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--skip-models", action="store_true")
ap.add_argument("--skip-data", action="store_true")
ap.add_argument("--pool", type=int, default=4000, help="articles cached per (language, seed)")
args = ap.parse_args()

if not args.skip_models:
    for name in CFG["models"] + CFG["large_models"] + [CFG["untrained"]]:
        base, _, rev = name.partition("@")
        print("model", name, flush=True)
        snapshot_download(MODELS[base], revision=rev or None,
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*"])

if not args.skip_data:
    for lang in CFG["wikipedia_langs"]:
        for seed in CFG["seeds"]:
            path = wikipedia_pool_path(lang, seed)
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            with gzip.open(tmp, "wt", encoding="utf-8") as f:
                for text in islice(stream_wikipedia(lang, seed), args.pool):
                    f.write(json.dumps(text, ensure_ascii=False) + "\n")
            tmp.rename(path)
            print("wikipedia", path.name, f"{path.stat().st_size / 1e6:.1f} MB", flush=True)
    snapshot_download("Qwen/PolyMath", repo_type="dataset", local_dir=POLYMATH_DIR,
                      allow_patterns=[f"{l}/*.parquet" for l in CFG["polymath_langs"]])
    print("polymath", POLYMATH_DIR)

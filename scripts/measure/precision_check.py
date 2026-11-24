"""Numeric precision (fp32 / TF32 / bf16) and the KV-cache shortcut on a small extended logit matrix
(OLMo-2 1B, English Wikipedia, 60 histories x 200 futures, k = 50). The top-k columns are selected
once in fp32 and reused, so only the numerics differ between settings."""
import json, os, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch
from lrm.arrays import save_array
from lrm.config import PRECISION_DIR
from lrm.data import wikipedia_histories_futures
from lrm.matrix import extended_logit_matrix
from lrm.model import LM

CHUNK_TOKENS = int(os.environ.get("CHUNK_TOKENS", 6000))  # lower it if the GPU is shared
PRECISION_DIR.mkdir(parents=True, exist_ok=True)
hist, fut = wikipedia_histories_futures("en", 60, 200, seed=0)
log, topk = {}, None
for setting in ["fp32", "tf32", "bf16"]:
    lm = LM("olmo2-1b", dtype=torch.bfloat16 if setting == "bf16" else torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = setting == "tf32"
    H, F = [lm.encode(x) for x in hist], [lm.encode(x) for x in fut]
    torch.cuda.synchronize(); t = time.time()
    M, selected = extended_logit_matrix(lm, H, F, 50, topk=topk, chunk_tokens=CHUNK_TOKENS)
    torch.cuda.synchronize()
    topk = selected if topk is None else topk
    log[setting] = dict(seconds=time.time() - t, seqs=len(H) * len(F))
    save_array(PRECISION_DIR / f"precision_{setting}.npy", M)
    if setting == "fp32":
        # KV-cache shortcut vs. full recomputation on a subset of pairs
        log["kv_cache_max_abs_diff_fp32"] = max(
            float((lm.centered_logits_shared_prefix(lm.prefix + H[i], F[:32])
                   - lm.centered_logits([lm.prefix + H[i] + x for x in F[:32]])).abs().max()) for i in range(5))
    del lm; torch.cuda.empty_cache()
torch.backends.cuda.matmul.allow_tf32 = False
(PRECISION_DIR / "precision.json").write_text(json.dumps(log, indent=1))
print(log)

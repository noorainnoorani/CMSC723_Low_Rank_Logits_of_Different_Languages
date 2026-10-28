"""Construction of the truncated extended logit matrix L_{M,k}(H, F) (Golowich et al., 2025)."""
import numpy as np
import torch
from tqdm import tqdm


def _length_batches(lengths, max_tokens, max_batch):
    """Indices sorted by length, grouped so that batch_size * max_length <= max_tokens."""
    # Group similar lengths to reduce padding; an individually oversized sequence is returned alone.
    batch, cur_max = [], 0
    for idx in np.argsort(lengths):
        new_max = max(cur_max, lengths[idx])
        if batch and (new_max * (len(batch) + 1) > max_tokens or len(batch) >= max_batch):
            yield batch
            batch, new_max = [], lengths[idx]
        batch.append(idx)
        cur_max = new_max
    if batch:
        yield batch


def future_topk(lm, fut_ids, k, max_tokens=8192, max_batch=64):
    """For each future f, the k most likely next tokens after f alone (independent of any history)."""
    # Select column tokens from each future alone, independent of the history.
    seqs = [lm.prefix + f for f in fut_ids]
    out = [None] * len(seqs)
    for b in _length_batches([len(s) for s in seqs], max_tokens, max_batch):
        top = lm.centered_logits([seqs[i] for i in b]).topk(k, dim=-1).indices.cpu()
        for row, i in enumerate(b):
            out[i] = top[row]
    return torch.stack(out)  # [|F|, k], columns in descending probability


def extended_logit_matrix(lm, hist_ids, fut_ids, k, topk=None, max_chunk=64, chunk_tokens=6000):
    """Return (matrix [|H|, |F|*k] float32, topk [|F|, k]).

    Entry (h, (f, z)) = L_M[z | prefix + h + f]; columns are ordered future-major. Pass `topk` to
    reuse a column selection (e.g. across numeric precisions). Each history is encoded once and its
    KV cache is shared by chunks of futures whose size * (len(h) + len(f)) stays under chunk_tokens.
    """
    if topk is None:
        topk = future_topk(lm, fut_ids, k)
    torch.cuda.empty_cache()
    nH, nF = len(hist_ids), len(fut_ids)
    # Rows represent histories; columns represent (future, selected token). Flatten the last two axes below.
    M = np.zeros((nH, nF, k), dtype=np.float32)
    topk_dev = topk.to(lm.device)
    # Process futures in length order, then write results back in their original order.
    fut_order = np.argsort([len(f) for f in fut_ids])
    for hi in tqdm(range(nH), desc=f"L[{nH}x{nF}x{k}]", mininterval=10):
        lh, i = len(hist_ids[hi]) + len(lm.prefix), 0
        while i < nF:
            j = i + 1
            while j < nF and j - i < max_chunk and (j + 1 - i) * (lh + len(fut_ids[fut_order[j]])) <= chunk_tokens:
                j += 1
            chunk, i = fut_order[i:j], j
            L = lm.centered_logits_shared_prefix(lm.prefix + hist_ids[hi], [fut_ids[f] for f in chunk])
            M[hi, chunk] = L.gather(1, topk_dev[torch.as_tensor(chunk, device=lm.device)]).cpu().numpy()
    return M.reshape(nH, nF * k), topk

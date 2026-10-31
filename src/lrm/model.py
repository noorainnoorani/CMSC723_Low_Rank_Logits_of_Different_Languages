"""Model loading and last-position mean-centered logit extraction (decoder-only attention models)."""
import os
from contextlib import nullcontext
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "olmo2-1b": "allenai/OLMo-2-0425-1B",
    "qwen3-0.6b": "Qwen/Qwen3-0.6B-Base",
    "qwen3-8b": "Qwen/Qwen3-8B-Base",
    "olmo2-7b": "allenai/OLMo-2-1124-7B",
}


class LM:
    def __init__(self, name, device="cuda", dtype=torch.float32, model_path=None, prefix="separator",
                 autocast_dtype=None, tokenizer_revision=None):
        # "name@revision" selects a checkpoint branch, e.g. "olmo2-1b@stage1-step0-tokens0B".
        # prefix="separator": BOS (or EOS) before every sequence; "default": the special tokens the
        # tokenizer itself adds (used by the paper reproduction, lrm.reproduction).
        # Resolve the model alias and revision; a local path is loaded without network access.
        base_name, _, revision = name.partition("@")
        path = str(model_path) if model_path is not None else MODELS.get(base_name, base_name)
        self.name = name
        self.device = device
        self.autocast_dtype = autocast_dtype
        local = model_path is not None
        self.tok = AutoTokenizer.from_pretrained(
            path, revision=None if local else tokenizer_revision,
            local_files_only=local)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=dtype, revision=None if local else revision or None,
            local_files_only=local).to(device).eval()
        # State-space models cannot continue a replicated cache with several tokens; they recompute.
        self.recurrent = "mamba" in self.model.config.model_type
        if self.recurrent:
            from transformers.utils.import_utils import is_kernels_available
            hub_kernels = os.environ.get("USE_HUB_KERNELS", "1").upper() not in ("0", "OFF", "NO", "FALSE")
            if is_kernels_available() and hub_kernels:
                from transformers import KernelConfig
                # Transformers pins v3, which has no build for our Torch 2.11/cu128.
                # Override only Mamba's functions; v4 keeps the same Hub kernel API.
                functions = ("causal_conv1d_fn", "causal_conv1d_update", "mamba_inner_fn",
                             "selective_scan_fn", "selective_state_update")
                mapping = {name: {"cuda": (
                    f"kernels-community/mamba-ssm:{name}", {"version": 4})}
                    for name in functions}
                self.model.set_use_kernels(True, kernel_config=KernelConfig(
                    kernel_mapping=mapping, inherit_mapping=False))
        self.softcap = getattr(self.model.config, "final_logit_softcapping", None)
        # Separate the model body and output head to compute logits only for the final hidden state.
        self.base = getattr(self.model, self.model.base_model_prefix)
        self.head = self.model.get_output_embeddings()
        # Use either the tokenizer’s default special tokens or BOS/EOS as a document separator.
        if prefix == "default":
            with_special = self.tok("a b")["input_ids"]
            plain = self.tok("a b", add_special_tokens=False)["input_ids"]
            if with_special[len(with_special) - len(plain):] != plain:
                raise ValueError("tokenizer appends special tokens; default prefix is ambiguous")
            self.prefix = with_special[:len(with_special) - len(plain)]
        else:
            # Some tokenizers (e.g. Qwen) have no BOS; fall back to EOS as a document separator.
            sep = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id
            self.prefix = [sep] if sep is not None else []
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else (self.tok.eos_token_id or 0)
        self.vocab_size = len(self.tok)

    def encode(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _pad(self, seqs):
        """Right-pad token lists; returns ids, attention mask and lengths on the model device."""
        # Right-pad the sequences and retain their original lengths to locate the last token.
        lens = torch.tensor([len(s) for s in seqs], device=self.device)
        ids = torch.full((len(seqs), int(lens.max())), self.pad_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            mask[i, :len(s)] = 1
        return ids.to(self.device), mask.to(self.device), lens

    def _center(self, h_last):
        """Mean-centered logits L[z|y] = logits - mean(logits) (log-softmax only shifts by a constant)."""
        logits = self.head(h_last.to(self.head.weight.dtype)).float()
        # Apply the model’s output softcap when present, matching its normal forward pass.
        if self.softcap:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        # Drop padded (untrained) vocabulary rows so the mean runs over the real token set Sigma.
        logits = logits[:, :self.vocab_size]
        return logits - logits.mean(dim=-1, keepdim=True)

    @torch.no_grad()
    def centered_logits(self, seqs):
        """Mean-centered next-token logits after each sequence. Returns float32 [batch, |Sigma|]."""
        ids, mask, lens = self._pad(seqs)
        context = (torch.autocast(torch.device(self.device).type, dtype=self.autocast_dtype)
                   if self.autocast_dtype is not None else nullcontext())
        with context:
            h = self.base(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        return self._center(h[torch.arange(len(seqs), device=self.device), lens - 1])

    @torch.no_grad()
    def centered_logits_shared_prefix(self, prefix, conts):
        """centered_logits([prefix + c for c in conts]), encoding the shared prefix only once:
        its KV cache is replicated across the batch of continuations."""
        # State-space models recompute each sequence because their cache cannot be shared this way.
        if self.recurrent:
            return self.centered_logits([prefix + c for c in conts])
        # Compute the common prefix once and replicate its KV cache for each continuation.
        cache = self.base(input_ids=torch.tensor([prefix], device=self.device), use_cache=True).past_key_values
        cache.batch_repeat_interleave(len(conts))
        ids, mask, lens = self._pad(conts)
        # The attention mask covers both the cached prefix and the new continuation.
        full_mask = torch.cat([torch.ones((len(conts), len(prefix)), dtype=mask.dtype, device=self.device), mask], 1)
        h = self.base(input_ids=ids, attention_mask=full_mask, past_key_values=cache, use_cache=True).last_hidden_state
        return self._center(h[torch.arange(len(conts), device=self.device), lens - 1])

from typing import Optional
import torch
import torch.nn.functional as F

from emsyai.model.transformer import EmsyAIModel
from emsyai.tokenizer import BPETokenizer


def init_kv_cache(
    model: EmsyAIModel,
    batch_size: int,
    device: torch.device,
    dtype: Optional[torch.dtype] = None,
    max_cache_len: Optional[int] = None,
):
    """
    Initializes empty KV Cache tensors for all layers.
    Shape per layer: (Batch, CacheLen, KVHeads, HeadDim)
    """
    cache = []
    head_dim = model.dim // model.layers[0].attention.n_heads
    n_kv_heads = model.layers[0].attention.n_kv_heads
    cache_dtype = dtype if dtype is not None else next(model.parameters()).dtype
    cache_len = min(max_cache_len, model.max_seq_len) if max_cache_len is not None else model.max_seq_len

    for _ in range(model.n_layers):
        k_cache = torch.zeros(batch_size, cache_len, n_kv_heads, head_dim, device=device, dtype=cache_dtype)
        v_cache = torch.zeros(batch_size, cache_len, n_kv_heads, head_dim, device=device, dtype=cache_dtype)
        cache.append((k_cache, v_cache))
    return cache


@torch.inference_mode()
def generate(
    model: EmsyAIModel,
    tokenizer: BPETokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.2,
    device: str = "cpu",
    allowed_special: Optional[set] = None,
    dtype: Optional[torch.dtype] = None,
) -> str:
    """
    Autoregressive text generation using tight KV Cache, BF16/FP16 autocast on CUDA,
    and an O(1) GPU boolean repetition-penalty mask.
    """
    model.eval()
    target_device = torch.device(device)
    if next(model.parameters()).device != target_device:
        model.to(target_device)

    use_cuda = target_device.type == "cuda"
    model_dtype = next(model.parameters()).dtype
    amp_dtype = dtype if dtype is not None else model_dtype
    # Only wrap in autocast when the caller explicitly requests a different compute dtype than
    # the model's native weight dtype (avoiding per-token weight casting overhead on B=1 decode).
    use_amp = use_cuda and amp_dtype != model_dtype and amp_dtype in (torch.bfloat16, torch.float16)

    # 1. Encode prompt and keep within model context window
    input_ids = tokenizer.encode(prompt, allowed_special=allowed_special)
    if not input_ids:
        return prompt
    if len(input_ids) >= model.max_seq_len:
        input_ids = input_ids[-(model.max_seq_len - 1) :]

    eos_id = tokenizer.eos_token_id
    tokens = torch.tensor([input_ids], dtype=torch.long, device=target_device)

    # O(1) GPU repetition penalty mask (avoids Python set/list rebuild + CPU->GPU sync every token)
    seen_mask = None
    if repetition_penalty != 1.0:
        seen_mask = torch.zeros(model.vocab_size, dtype=torch.bool, device=target_device)
        seen_mask[tokens[0]] = True

    # 2. Allocate KV Cache tightly sized to prompt + max_new_tokens in amp_dtype
    needed_len = min(model.max_seq_len, len(input_ids) + max_new_tokens)
    kv_caches = init_kv_cache(
        model,
        batch_size=1,
        device=target_device,
        dtype=amp_dtype if use_amp else next(model.parameters()).dtype,
        max_cache_len=needed_len,
    )

    def apply_rep_penalty(next_logits: torch.Tensor) -> torch.Tensor:
        if seen_mask is not None:
            scores = next_logits[0, seen_mask]
            next_logits[0, seen_mask] = torch.where(
                scores < 0, scores * repetition_penalty, scores / repetition_penalty
            )
        return next_logits

    # 3. Prefill phase
    with torch.amp.autocast(device_type="cuda" if use_cuda else "cpu", dtype=amp_dtype, enabled=use_amp):
        logits, _ = model(tokens, start_pos=0, kv_caches=kv_caches)
    next_token_logits = apply_rep_penalty(logits[:, -1, :].float())

    generated_ids = []
    start_pos = tokens.shape[1]

    next_token = _sample(next_token_logits, temperature, top_k, top_p)
    tok_id = int(next_token.item())
    if tok_id == eos_id:
        return prompt

    generated_ids.append(tok_id)
    if seen_mask is not None:
        seen_mask[next_token] = True

    # 4. Decode phase
    for _ in range(max_new_tokens - 1):
        if start_pos >= needed_len:
            break

        step_tokens = next_token.view(1, 1)
        with torch.amp.autocast(device_type="cuda" if use_cuda else "cpu", dtype=amp_dtype, enabled=use_amp):
            logits, _ = model(step_tokens, start_pos=start_pos, kv_caches=kv_caches)
        next_token_logits = apply_rep_penalty(logits[:, -1, :].float())

        next_token = _sample(next_token_logits, temperature, top_k, top_p)
        tok_id = int(next_token.item())
        if tok_id == eos_id:
            break

        generated_ids.append(tok_id)
        if seen_mask is not None:
            seen_mask[next_token] = True
        start_pos += 1

    return prompt + tokenizer.decode(generated_ids)


def _sample(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
    """Temperature + Top-K + Top-P (Nucleus) sampling."""
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1)

    logits = logits / temperature

    if top_k > 0:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = -float("Inf")

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False

        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        logits[indices_to_remove] = -float("Inf")

    probs = F.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)
    return next_token.squeeze(1)

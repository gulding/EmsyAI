from typing import Any, Optional, Tuple
import torch
import torch.nn.functional as F

try:
    from torch.nn.attention.flex_attention import create_block_mask
except ImportError:
    create_block_mask = None


def _compute_doc_and_position_ids(
    x: torch.Tensor,
    eos_id: int,
    t_idx: Optional[torch.Tensor] = None,
    zero_idx: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T = x.shape
    device = x.device

    is_eos = x == eos_id
    shifted_eos = torch.zeros_like(is_eos)
    if T > 1:
        shifted_eos[:, 1:] = is_eos[:, :-1]

    doc_ids = shifted_eos.cumsum(dim=1)

    if t_idx is None or t_idx.shape != (B, T) or t_idx.device != device:
        t_idx = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
    if zero_idx is None or zero_idx.shape != (B, T) or zero_idx.device != device:
        zero_idx = torch.zeros((B, T), dtype=t_idx.dtype, device=device)

    doc_start_markers = torch.where(shifted_eos, t_idx, zero_idx)
    doc_starts = torch.cummax(doc_start_markers, dim=1).values
    position_ids = t_idx - doc_starts
    return doc_ids, position_ids


def build_document_packing_tensors(
    x: torch.Tensor,
    y: torch.Tensor,
    eos_id: int,
    dtype: torch.dtype,
    doc_aware: bool = True,
    causal_mask: Optional[torch.Tensor] = None,
    t_idx: Optional[torch.Tensor] = None,
    zero_idx: Optional[torch.Tensor] = None,
    attn_backend: str = "sdpa",
) -> Tuple[Optional[Any], Optional[torch.Tensor], torch.Tensor]:
    """
    Constructs Document-Aware Packing tensors for packed token sequences separated by `eos_id`.

      1. Masks target positions where `x == eos_id` to `-100` so cross-entropy never penalizes
         failing to predict the first token of the next unrelated document.
      2. Computes per-document `position_ids` that reset to 0 immediately after each `<|eos|>`
         so RoPE treats every packed document as starting at position 0.
      3. Depending on `attn_backend`:
         - `"sdpa"`: builds dense block-diagonal causal float mask `(B, 1, T, T)`.
         - `"flex"`: builds a block-sparse `BlockMask` for `flex_attention` (skips empty
           cross-document blocks cleanly on Linux/WSL2 Triton).
    """
    targets = y.clone()
    targets[x == eos_id] = -100

    if not doc_aware:
        return None, None, targets

    B, T = x.shape
    device = x.device
    doc_ids, position_ids = _compute_doc_and_position_ids(x, eos_id, t_idx=t_idx, zero_idx=zero_idx)

    if attn_backend == "flex":
        if create_block_mask is None:
            raise RuntimeError("FlexAttention requires PyTorch >= 2.5 with `torch.nn.attention.flex_attention`.")

        def doc_causal_mask(b, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])

        block_mask = create_block_mask(doc_causal_mask, B=B, H=None, Q_LEN=T, KV_LEN=T, device=device)
        return block_mask, position_ids, targets

    same_doc_mask = doc_ids.unsqueeze(-1) == doc_ids.unsqueeze(-2)
    if causal_mask is None or causal_mask.shape[-1] != T or causal_mask.device != device:
        causal_mask = torch.tril(torch.ones((T, T), dtype=torch.bool, device=device)).unsqueeze(0)
    final_mask = causal_mask & same_doc_mask

    attention_mask = torch.zeros((B, 1, T, T), dtype=dtype, device=device)
    attention_mask.masked_fill_(~final_mask.unsqueeze(1), float("-inf"))

    return attention_mask, position_ids, targets


def chunked_lm_head_cross_entropy_backward(
    hidden_states: torch.Tensor,
    lm_head: torch.nn.Linear,
    targets: torch.Tensor,
    chunk_size: int = 1024,
    loss_scale_div: int = 1,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> torch.Tensor:
    """
    Computes exact LM-head projection + cross-entropy loss and runs backward() in token
    chunks, avoiding materializing the full `(B*T, vocab_size)` logits + FP32 softmax
    buffers simultaneously (~0.9-1.2 GB VRAM savings at V=32,000).
    """
    h_flat = hidden_states.reshape(-1, hidden_states.size(-1))
    t_flat = targets.reshape(-1)
    n_tokens = h_flat.size(0)
    valid_total = (t_flat != -100).sum().clamp_min(1)
    denom = valid_total.to(torch.float32) * float(loss_scale_div)

    h_det = h_flat.detach().requires_grad_(True)
    total_loss = torch.zeros((), device=h_flat.device, dtype=torch.float32)

    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        logits_c = lm_head(h_det[start:end])
        c_loss = F.cross_entropy(logits_c, t_flat[start:end], ignore_index=-100, reduction="sum") / denom
        total_loss = total_loss + c_loss.detach().float()
        if scaler is not None and scaler.is_enabled():
            scaler.scale(c_loss).backward()
        else:
            c_loss.backward()

    h_flat.backward(h_det.grad)
    return total_loss

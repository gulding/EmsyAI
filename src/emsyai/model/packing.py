from typing import Optional, Tuple
import torch


def build_document_packing_tensors(
    x: torch.Tensor,
    y: torch.Tensor,
    eos_id: int,
    dtype: torch.dtype,
    doc_aware: bool = True,
    causal_mask: Optional[torch.Tensor] = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
    """
    Constructs Document-Aware Packing tensors for packed token sequences separated by `eos_id`.

    Fixes all three subtle packing bugs:
      1. Masks target positions where `x == eos_id` to `-100` so cross-entropy never penalizes
         failing to predict the first token of the next unrelated document.
      2. Computes per-document `position_ids` that reset to 0 immediately after each `<|eos|>`
         so RoPE treats every packed document as starting at position 0.
      3. Builds a block-diagonal causal additive mask `(B, 1, T, T)` blocking cross-document
         attention when `doc_aware=True`, or returns `attention_mask=None` when `doc_aware=False`
         to hit PyTorch's fast causal FlashAttention kernel.

    Note: The `<|eos|>` token itself remains inside the document it terminates (attending to
    that document and taking its final RoPE position), while the very next token starts a new
    `doc_id` with `position_id = 0`.
    """
    targets = y.clone()
    targets[x == eos_id] = -100

    if not doc_aware:
        return None, None, targets

    B, T = x.shape
    device = x.device

    is_eos = x == eos_id
    shifted_eos = torch.zeros_like(is_eos)
    if T > 1:
        shifted_eos[:, 1:] = is_eos[:, :-1]

    # Document IDs increment immediately AFTER each <|eos|> token
    doc_ids = shifted_eos.cumsum(dim=1)

    # Reset RoPE position_ids to 0 at t=0 and at every document start (shifted_eos == True)
    t_idx = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
    doc_start_markers = torch.where(shifted_eos, t_idx, torch.zeros_like(t_idx))
    doc_starts = torch.cummax(doc_start_markers, dim=1).values
    position_ids = t_idx - doc_starts

    # Block-diagonal causal mask (diagonal is always True, so softmax never sees all -inf)
    same_doc_mask = doc_ids.unsqueeze(-1) == doc_ids.unsqueeze(-2)
    if causal_mask is None or causal_mask.shape[-1] != T or causal_mask.device != device:
        causal_mask = torch.tril(torch.ones((T, T), dtype=torch.bool, device=device)).unsqueeze(0)
    final_mask = causal_mask & same_doc_mask

    attention_mask = torch.zeros((B, 1, T, T), dtype=dtype, device=device)
    attention_mask.masked_fill_(~final_mask.unsqueeze(1), float("-inf"))

    return attention_mask, position_ids, targets

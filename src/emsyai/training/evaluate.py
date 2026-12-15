import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from emsyai.model.generate import generate
from emsyai.model.packing import build_document_packing_tensors
from emsyai.model.transformer import EmsyAIModel
from emsyai.tokenizer import BPETokenizer


@torch.no_grad()
def evaluate_loss_and_perplexity(
    model: EmsyAIModel,
    val_loader,
    device: str,
    max_batches: int = 40,
    eos_id: Optional[int] = None,
    doc_aware: bool = False,
    dtype: Optional[torch.dtype] = None,
) -> Tuple[float, float, int]:
    """
    Computes exact token-weighted cross-entropy loss and perplexity on a validation iterator.
    Supports mixed precision and V5 document-aware packing (with EOS target masking and
    per-document RoPE position resets).
    """
    was_training = model.training
    model.eval()

    if dtype is None:
        dtype = (
            torch.bfloat16
            if ("cuda" in device and torch.cuda.is_available() and torch.cuda.is_bf16_supported())
            else torch.float32
        )

    total_nll = 0.0
    total_valid_tokens = 0
    causal_cache = None

    for i, (x, y) in enumerate(val_loader):
        if i >= max_batches:
            break

        x, y = x.to(device), y.to(device)
        T = x.shape[1]

        if eos_id is not None:
            if doc_aware and (causal_cache is None or causal_cache.shape[-1] != T):
                causal_cache = torch.tril(torch.ones((T, T), dtype=torch.bool, device=device)).unsqueeze(0)
            attn_mask, pos_ids, targets = build_document_packing_tensors(
                x, y, eos_id=eos_id, dtype=dtype, doc_aware=doc_aware, causal_mask=causal_cache
            )
        else:
            attn_mask, pos_ids, targets = None, None, y

        use_amp = "cuda" in device and dtype in (torch.bfloat16, torch.float16)
        with torch.amp.autocast(device_type="cuda" if "cuda" in device else "cpu", dtype=dtype, enabled=use_amp):
            logits, _ = model(x, attention_mask=attn_mask, position_ids=pos_ids)
            loss_sum = F.cross_entropy(
                logits.view(-1, logits.size(-1)).float(),
                targets.view(-1),
                ignore_index=-100,
                reduction="sum",
            )

        valid = int((targets != -100).sum().item())
        total_nll += float(loss_sum.item())
        total_valid_tokens += valid

    avg_loss = total_nll / max(total_valid_tokens, 1)
    perplexity = math.exp(min(avg_loss, 50.0))

    if was_training:
        model.train()
    return avg_loss, perplexity, total_valid_tokens


@torch.no_grad()
def evaluate_perplexity(
    model: EmsyAIModel,
    val_loader,
    device: str,
    max_batches: int = 20,
    eos_id: Optional[int] = None,
    doc_aware: bool = False,
    dtype: Optional[torch.dtype] = None,
) -> float:
    """Backward-compatible wrapper returning validation perplexity."""
    _, ppl, _ = evaluate_loss_and_perplexity(
        model,
        val_loader,
        device=device,
        max_batches=max_batches,
        eos_id=eos_id,
        doc_aware=doc_aware,
        dtype=dtype,
    )
    return ppl


def generate_sample(
    model: EmsyAIModel,
    tokenizer: BPETokenizer,
    device: str,
    prompt: str = "def calculate_fibonacci(n):\n",
    max_new_tokens: int = 64,
    temperature: float = 0.7,
):
    """Generates a sample completion to inspect qualitative model behavior."""
    was_training = model.training
    print("\n" + "=" * 60)
    print(f"Sample completion for prompt: {prompt!r}")
    print("=" * 60)
    try:
        output = generate(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            device=device,
        )
        print(output)
    except Exception as e:
        print(f"Generation failed: {e}")
    print("=" * 60 + "\n")
    if was_training:
        model.train()

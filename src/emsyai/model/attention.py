from typing import Any, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from emsyai.model.embedding import apply_rotary_emb

try:
    from torch.nn.attention.flex_attention import BlockMask, flex_attention as _flex_attention
except ImportError:
    BlockMask = None
    _flex_attention = None


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    Repeats Key/Value heads to match Query heads in GQA.
    Input:  (Batch, SeqLen, KVHeads, HeadDim)
    Output: (Batch, SeqLen, KVHeads * n_rep, HeadDim)
    """
    if n_rep == 1:
        return x
    B, SeqLen, KVHeads, HeadDim = x.shape
    x = x[:, :, :, None, :].expand(B, SeqLen, KVHeads, n_rep, HeadDim)
    return x.reshape(B, SeqLen, KVHeads * n_rep, HeadDim)


class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention (GQA) with optional per-head QK-Norm, KV Cache, fused QKV
    projection (`fused_qkv=True` in V5+), and dual SDPA / FlexAttention backends.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: int,
        max_seq_len: int = 512,
        qk_norm: bool = False,
        rms_norm_eps: float = 1e-6,
        fused_qkv: bool = False,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = dim // n_heads
        self.q_dim = n_heads * self.head_dim
        self.kv_dim = n_kv_heads * self.head_dim
        self.fused_qkv = fused_qkv

        if fused_qkv:
            self.wqkv = nn.Linear(dim, self.q_dim + 2 * self.kv_dim, bias=False)
        else:
            self.wq = nn.Linear(dim, self.q_dim, bias=False)
            self.wk = nn.Linear(dim, self.kv_dim, bias=False)
            self.wv = nn.Linear(dim, self.kv_dim, bias=False)

        self.wo = nn.Linear(self.q_dim, dim, bias=False)

        self.qk_norm = qk_norm
        if self.qk_norm:
            from emsyai.model.normalization import RMSNorm

            self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int,
        freqs_cis: torch.Tensor,
        mask: Optional[Any] = None,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, SeqLen, _ = x.shape

        # 1. Project input to Q, K, V and split heads
        if self.fused_qkv:
            q_proj, k_proj, v_proj = self.wqkv(x).split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
        else:
            q_proj = self.wq(x)
            k_proj = self.wk(x)
            v_proj = self.wv(x)

        xq = q_proj.view(B, SeqLen, self.n_heads, self.head_dim)
        xk = k_proj.view(B, SeqLen, self.n_kv_heads, self.head_dim)
        xv = v_proj.view(B, SeqLen, self.n_kv_heads, self.head_dim)

        # 1.5 Per-head QK-Norm before RoPE
        if getattr(self, "qk_norm", False):
            xq = self.q_norm(xq)
            xk = self.k_norm(xk)

        # 2. Apply Rotary Positional Embeddings
        xq, xk = apply_rotary_emb(xq, xk, freqs_cis=freqs_cis)

        # 3. KV Cache update (inference)
        if kv_cache is not None:
            cache_k, cache_v = kv_cache
            cache_k[:B, start_pos : start_pos + SeqLen] = xk.to(cache_k.dtype)
            cache_v[:B, start_pos : start_pos + SeqLen] = xv.to(cache_v.dtype)
            keys = cache_k[:B, : start_pos + SeqLen]
            values = cache_v[:B, : start_pos + SeqLen]
        else:
            keys, values = xk, xv

        # 4. Attention backend dispatch:
        #    - FlexAttention block-sparse kernel when given a `BlockMask` (Linux/WSL2 Triton)
        #    - Native SDPA with explicit `repeat_kv` otherwise (benchmarked 5.6x faster than
        #      `enable_gqa=True` on PyTorch 2.5.1+cu121 Windows RTX 3060)
        if BlockMask is not None and isinstance(mask, BlockMask):
            xq_t = xq.transpose(1, 2)
            k_t = keys.transpose(1, 2)
            v_t = values.transpose(1, 2)
            output = _flex_attention(xq_t, k_t, v_t, block_mask=mask, enable_gqa=(self.n_rep > 1))
        else:
            keys = repeat_kv(keys, self.n_rep)
            values = repeat_kv(values, self.n_rep)

            xq = xq.transpose(1, 2)
            keys = keys.transpose(1, 2)
            values = values.transpose(1, 2)

            is_causal = mask is None and SeqLen > 1
            output = F.scaled_dot_product_attention(
                xq,
                keys,
                values,
                attn_mask=mask if not is_causal else None,
                dropout_p=0.0,
                is_causal=is_causal,
            )

        output = output.transpose(1, 2).contiguous().view(B, SeqLen, -1)
        return self.wo(output), ((xk, xv) if kv_cache is not None else None)

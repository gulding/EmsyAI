import math
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from emsyai.model.attention import GroupedQueryAttention
from emsyai.model.embedding import precompute_freqs_cis
from emsyai.model.feedforward import SwiGLUFeedForward
from emsyai.model.normalization import RMSNorm


class TransformerBlock(nn.Module):
    """
    A single decoder-only Pre-Norm Transformer block:
      x = x + Attention(RMSNorm(x))
      x = x + SwiGLU(RMSNorm(x))
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: int,
        hidden_dim: int,
        max_seq_len: int = 512,
        dropout: float = 0.0,
        rms_norm_eps: float = 1e-6,
        qk_norm: bool = False,
        fused_projections: bool = False,
    ):
        super().__init__()
        self.attention_norm = RMSNorm(dim, eps=rms_norm_eps)
        self.attention = GroupedQueryAttention(
            dim,
            n_heads,
            n_kv_heads,
            max_seq_len,
            qk_norm=qk_norm,
            rms_norm_eps=rms_norm_eps,
            fused_qkv=fused_projections,
        )
        self.ffn_norm = RMSNorm(dim, eps=rms_norm_eps)
        self.feed_forward = SwiGLUFeedForward(dim, hidden_dim, fused_gate_up=fused_projections)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int,
        freqs_cis: torch.Tensor,
        mask: Optional[Any],
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        attn_out, kv_states = self.attention(self.attention_norm(x), start_pos, freqs_cis, mask, kv_cache)
        if self.dropout is not None:
            attn_out = self.dropout(attn_out)
        x = x + attn_out

        ffn_out = self.feed_forward(self.ffn_norm(x))
        if self.dropout is not None:
            ffn_out = self.dropout(ffn_out)
        x = x + ffn_out

        return x, kv_states


class EmsyAIModel(nn.Module):
    """The full EmsyAI decoder-only language model."""

    def __init__(
        self,
        vocab_size: int = 16000,
        dim: int = 896,
        n_layers: int = 16,
        n_heads: int = 14,
        n_kv_heads: int = 2,
        hidden_dim: int = 2560,
        max_seq_len: int = 4096,
        rope_theta: float = 50000.0,
        dropout: float = 0.0,
        rms_norm_eps: float = 1e-6,
        qk_norm: bool = False,
        fused_projections: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.n_layers = n_layers
        self.max_seq_len = max_seq_len
        self.fused_projections = fused_projections
        self.gradient_checkpointing = False

        self.tok_embeddings = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    dim,
                    n_heads,
                    n_kv_heads,
                    hidden_dim,
                    max_seq_len,
                    dropout,
                    rms_norm_eps,
                    qk_norm,
                    fused_projections=fused_projections,
                )
                for _ in range(n_layers)
            ]
        )

        self.norm = RMSNorm(dim, eps=rms_norm_eps)
        self.output = nn.Linear(dim, vocab_size, bias=False)
        self.output.weight = self.tok_embeddings.weight

        self.register_buffer(
            "freqs_cis",
            precompute_freqs_cis(dim // n_heads, max_seq_len * 2, theta=rope_theta),
            persistent=False,
        )

        self.apply(self._init_weights)
        residual_std = 0.02 / math.sqrt(2 * self.n_layers)
        for layer in self.layers:
            torch.nn.init.normal_(layer.attention.wo.weight, mean=0.0, std=residual_std)
            torch.nn.init.normal_(layer.feed_forward.w2.weight, mean=0.0, std=residual_std)

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.gradient_checkpointing = enabled

    def _apply(self, fn, recurse: bool = True):
        # Keep RoPE `freqs_cis` in complex64 across `.half()` / `.bfloat16()` casts while
        # still moving it alongside model parameters on `.to(device)` calls.
        orig_freqs = self._buffers.pop("freqs_cis", None)
        try:
            super()._apply(fn, recurse=recurse)
        finally:
            if orig_freqs is not None:
                self._buffers["freqs_cis"] = orig_freqs.to(device=self.tok_embeddings.weight.device)
        return self

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward_hidden(
        self,
        tokens: torch.Tensor,
        start_pos: int = 0,
        kv_caches: Optional[list] = None,
        attention_mask: Optional[Any] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, list]:
        """
        Runs embedding + all transformer blocks + final RMSNorm, returning hidden states
        `(B, SeqLen, dim)` before the LM head projection.
        """
        _, SeqLen = tokens.shape
        h = self.tok_embeddings(tokens)

        if position_ids is not None:
            freqs_cis = self.freqs_cis[position_ids]
        else:
            freqs_cis = self.freqs_cis[start_pos : start_pos + SeqLen]

        if attention_mask is not None:
            mask = attention_mask
        elif SeqLen > 1 and start_pos > 0:
            mask = torch.full((SeqLen, SeqLen), float("-inf"), device=h.device, dtype=h.dtype)
            mask = torch.triu(mask, diagonal=1)
            mask = torch.hstack([torch.zeros((SeqLen, start_pos), device=h.device, dtype=h.dtype), mask])
            mask = mask.view(1, 1, SeqLen, SeqLen + start_pos)
        else:
            mask = None

        use_ckpt = self.gradient_checkpointing and self.training and kv_caches is None
        new_kv_caches = []

        for i, layer in enumerate(self.layers):
            layer_cache = kv_caches[i] if kv_caches is not None else None
            if use_ckpt:
                h, updated_cache = grad_checkpoint(
                    layer, h, start_pos, freqs_cis, mask, None, use_reentrant=False
                )
            else:
                h, updated_cache = layer(h, start_pos, freqs_cis, mask, layer_cache)
            if updated_cache is not None:
                new_kv_caches.append(updated_cache)

        h = self.norm(h)
        return h, new_kv_caches

    def forward(
        self,
        tokens: torch.Tensor,
        start_pos: int = 0,
        kv_caches: Optional[list] = None,
        attention_mask: Optional[Any] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, list]:
        h, new_kv_caches = self.forward_hidden(
            tokens,
            start_pos=start_pos,
            kv_caches=kv_caches,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        logits = self.output(h)
        return logits, new_kv_caches

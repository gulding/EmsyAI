import math
import torch
import torch.nn as nn
from emsyai.model.transformer import EmsyAIModel


class LoRALinear(nn.Module):
    """
    Low-Rank Adaptation (LoRA) wrapper for a linear layer.

    Instead of training the original W matrix (which is frozen), we train two small
    matrices A and B. The forward pass becomes:
    y = x @ W^T + x @ (A @ B)^T * (alpha / rank)
    """

    def __init__(self, linear: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        self.linear = linear
        self.linear.weight.requires_grad = False
        if self.linear.bias is not None:
            self.linear.bias.requires_grad = False

        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.merged = False

        in_features = linear.in_features
        out_features = linear.out_features

        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    @torch.no_grad()
    def merge(self):
        """Fold B @ A into the base linear weight for zero-overhead inference."""
        if getattr(self, "merged", False):
            return
        delta_w = (self.lora_B.weight.float() @ self.lora_A.weight.float()) * self.scaling
        self.linear.weight.data.add_(delta_w.to(self.linear.weight.dtype))
        self.merged = True

    @torch.no_grad()
    def unmerge(self):
        """Remove the folded weights if you need to resume training."""
        if not getattr(self, "merged", False):
            return
        delta_w = (self.lora_B.weight.float() @ self.lora_A.weight.float()) * self.scaling
        self.linear.weight.data.sub_(delta_w.to(self.linear.weight.dtype))
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "merged", False):
            return self.linear(x)
        base_output = self.linear(x)
        lora_output = self.lora_B(self.lora_A(self.dropout(x))) * self.scaling
        return base_output + lora_output


def apply_lora(model: EmsyAIModel, rank: int = 8, alpha: float = 16.0) -> None:
    """Replaces all Attention and FFN Linear layers (both fused and unfused) with LoRALinear."""
    for layer in model.layers:
        if getattr(layer.attention, "fused_qkv", False):
            layer.attention.wqkv = LoRALinear(layer.attention.wqkv, rank=rank, alpha=alpha)
        else:
            layer.attention.wq = LoRALinear(layer.attention.wq, rank=rank, alpha=alpha)
            layer.attention.wk = LoRALinear(layer.attention.wk, rank=rank, alpha=alpha)
            layer.attention.wv = LoRALinear(layer.attention.wv, rank=rank, alpha=alpha)
        layer.attention.wo = LoRALinear(layer.attention.wo, rank=rank, alpha=alpha)

        if getattr(layer.feed_forward, "fused_gate_up", False):
            layer.feed_forward.w13 = LoRALinear(layer.feed_forward.w13, rank=rank, alpha=alpha)
        else:
            layer.feed_forward.w1 = LoRALinear(layer.feed_forward.w1, rank=rank, alpha=alpha)
            layer.feed_forward.w3 = LoRALinear(layer.feed_forward.w3, rank=rank, alpha=alpha)
        layer.feed_forward.w2 = LoRALinear(layer.feed_forward.w2, rank=rank, alpha=alpha)

    print(f"Applied LoRA to ALL linear layers (Rank={rank}, Alpha={alpha})")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable Params: {trainable_params:,} / Total Params: {total_params:,} ({100 * trainable_params / total_params:.2f}%)")


def merge_lora(model: EmsyAIModel) -> int:
    """Merge all LoRALinear adapters into their base weights for zero-overhead inference."""
    merged_count = 0
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge()
            merged_count += 1
    return merged_count

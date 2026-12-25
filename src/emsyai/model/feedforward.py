import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLUFeedForward(nn.Module):
    """
    SwiGLU FeedForward Network:
      output = (SiLU(x @ W_gate) * (x @ W_up)) @ W_down

    When `fused_gate_up=True` (V5+), `W_gate` and `W_up` are combined into a single
    `w13` linear layer of shape `(2 * hidden_dim, dim)` for higher Tensor Core GEMM
    utilization. `export_gguf.py` splits `w13` back into `ffn_gate` and `ffn_up`.
    """

    def __init__(self, dim: int, hidden_dim: int, fused_gate_up: bool = False):
        super().__init__()
        self.fused_gate_up = fused_gate_up
        self.hidden_dim = hidden_dim

        if fused_gate_up:
            self.w13 = nn.Linear(dim, 2 * hidden_dim, bias=False)
        else:
            self.w1 = nn.Linear(dim, hidden_dim, bias=False)
            self.w3 = nn.Linear(dim, hidden_dim, bias=False)

        self.w2 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused_gate_up:
            gate, up = self.w13(x).chunk(2, dim=-1)
        else:
            gate = self.w1(x)
            up = self.w3(x)
        return self.w2(F.silu(gate) * up)

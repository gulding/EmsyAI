import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """
    Root Mean Square Normalization (RMSNorm)

    Formula:
    RMSNorm(x) = (x / sqrt(Mean(x^2) + eps)) * weight

    Uses PyTorch's fused C++/CUDA `F.rms_norm` kernel when available (PyTorch >= 2.4),
    avoiding multiple elementwise kernel launches and intermediate FP32 activation copies.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self._has_fused = hasattr(F, "rms_norm")

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.mean(x.pow(2), dim=-1, keepdim=True)
        return x * torch.rsqrt(rms + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._has_fused:
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            return F.rms_norm(x, (self.dim,), w, self.eps)
        output = self._norm(x.float()).type_as(x)
        return output * self.weight

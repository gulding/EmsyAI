from dataclasses import dataclass
from typing import Dict


@dataclass
class ModelConfig:
    vocab_size: int = 16000
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: int = 4
    hidden_dim: int = 2048
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    dropout: float = 0.0
    rms_norm_eps: float = 1e-5
    qk_norm: bool = False
    fused_projections: bool = False


# V2: 88M parameter model
V2_CONFIG = ModelConfig(
    vocab_size=16000,
    dim=768,
    n_layers=12,
    n_heads=12,
    n_kv_heads=4,
    hidden_dim=2048,
    max_seq_len=1024,
    rope_theta=10000.0,
)

# V3: 154M Titan parameter model (Legacy)
V3_CONFIG = ModelConfig(
    vocab_size=16000,
    dim=896,
    n_layers=16,
    n_heads=14,
    n_kv_heads=2,
    hidden_dim=2560,
    max_seq_len=4096,
    rope_theta=50000.0,
)

# V4: 196M Chinchilla parameter model (Tensor Core Optimized)
V4_CONFIG = ModelConfig(
    vocab_size=16000,
    dim=1024,
    n_layers=16,
    n_heads=16,
    n_kv_heads=4,
    hidden_dim=2816,
    max_seq_len=4096,
    rope_theta=50000.0,
)

# V5: 213M Architectural Upgrade (32K Vocab, Per-Head QK-Norm, RoPE 500K, Fused QKV/SwiGLU)
V5_CONFIG = ModelConfig(
    vocab_size=32000,
    dim=1024,
    n_layers=16,
    n_heads=16,
    n_kv_heads=4,
    hidden_dim=2816,
    max_seq_len=4096,
    rope_theta=500000.0,
    dropout=0.0,
    rms_norm_eps=1e-6,
    qk_norm=True,
    fused_projections=True,
)

# V5-Compact: ~138M Chinchilla-friendly config for 1x RTX 3060 (~1.7x faster, higher tokens/param)
V5_COMPACT_CONFIG = ModelConfig(
    vocab_size=32000,
    dim=768,
    n_layers=18,
    n_heads=12,
    n_kv_heads=4,
    hidden_dim=2048,
    max_seq_len=4096,
    rope_theta=500000.0,
    dropout=0.0,
    rms_norm_eps=1e-6,
    qk_norm=True,
    fused_projections=True,
)

MODEL_CONFIGS: Dict[str, ModelConfig] = {
    "v2": V2_CONFIG,
    "v3": V3_CONFIG,
    "v4": V4_CONFIG,
    "v5": V5_CONFIG,
    "v5_compact": V5_COMPACT_CONFIG,
}

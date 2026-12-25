import argparse
import os
from typing import Dict, Optional

import numpy as np
import torch
from gguf import GGUFWriter

from emsyai.config import MODEL_CONFIGS, ModelConfig
from emsyai.tokenizer import BPETokenizer

VERSION_NAMES: Dict[str, str] = {
    "v2": "EmsyAI-v2",
    "v3": "EmsyAI-v3-Titan",
    "v4": "EmsyAI-v4",
    "v5": "EmsyAI-v5",
    "v5_compact": "EmsyAI-v5-Compact",
}


def permute_interleaved_to_neox_linear(weight: torch.Tensor, n_heads: int) -> torch.Tensor:
    """
    Convert a Q/K projection matrix `(n_heads * head_dim, dim)` from Llama-original
    interleaved RoPE layout `(0, 1, 2, 3, ...)` to NEOX/Qwen3 half-split RoPE layout
    `(0, 2, 4, ..., 1, 3, 5, ...)` per head.
    """
    out_dim, in_dim = weight.shape
    head_dim = out_dim // n_heads
    return (
        weight.view(n_heads, head_dim // 2, 2, in_dim)
        .transpose(1, 2)
        .contiguous()
        .view(out_dim, in_dim)
    )


def permute_interleaved_to_neox_norm(weight: torch.Tensor) -> torch.Tensor:
    """Convert a per-head RMSNorm scale vector `(head_dim,)` from interleaved to NEOX layout."""
    head_dim = weight.shape[0]
    return weight.view(head_dim // 2, 2).transpose(0, 1).contiguous().view(head_dim)


def load_and_merge(
    base_ckpt: str,
    lora_ckpt: Optional[str] = None,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
) -> Dict[str, torch.Tensor]:
    base_state = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    if "model_state_dict" in base_state:
        base_state = base_state["model_state_dict"]

    # Strip any accidental `_orig_mod.` prefix from torch.compile checkpoints
    merged_state = {k.replace("_orig_mod.", ""): v.clone() for k, v in base_state.items()}
    print(f"Loaded base model ({len(merged_state)} tensors) from {base_ckpt}")

    if lora_ckpt:
        lora_state = torch.load(lora_ckpt, map_location="cpu", weights_only=False)
        if "model_state_dict" in lora_state:
            lora_state = lora_state["model_state_dict"]
        lora_state = {k.replace("_orig_mod.", ""): v for k, v in lora_state.items()}
        print(f"Merging LoRA weights ({len(lora_state)} tensors) from {lora_ckpt}")

        scaling = lora_alpha / lora_rank
        for k in list(lora_state.keys()):
            if k.endswith("lora_A.weight"):
                prefix = k[: -len("lora_A.weight")]
                A = lora_state[k].float()
                B = lora_state[prefix + "lora_B.weight"].float()
                update = (B @ A) * scaling

                if prefix + "linear.weight" in merged_state:
                    target_key = prefix + "linear.weight"
                elif prefix + "weight" in merged_state:
                    target_key = prefix + "weight"
                else:
                    print(f"Warning: Could not find base tensor for LoRA key {k}")
                    continue

                merged_state[target_key] = (merged_state[target_key].float() + update).to(
                    merged_state[target_key].dtype
                )

    return merged_state


def export_to_gguf(
    merged_state: Dict[str, torch.Tensor],
    tokenizer_path: str,
    out_file: str,
    version: str,
    outtype: str = "f32",
    model_name: Optional[str] = None,
):
    if version not in MODEL_CONFIGS:
        raise ValueError(f"Unsupported version {version!r}. Choose from {list(MODEL_CONFIGS.keys())}.")

    cfg: ModelConfig = MODEL_CONFIGS[version]
    head_dim = cfg.dim // cfg.n_heads
    q_dim = cfg.n_heads * head_dim
    kv_dim = cfg.n_kv_heads * head_dim

    arch = "qwen3" if cfg.qk_norm else "llama"
    use_neox_rope = arch == "qwen3"

    print(
        f"Exporting {version} to GGUF (arch={arch}, outtype={outtype}, "
        f"rope_theta={cfg.rope_theta:g}, qk_norm={cfg.qk_norm})..."
    )
    writer = GGUFWriter(out_file, arch)

    writer.add_name(model_name or VERSION_NAMES.get(version, f"EmsyAI-{version}"))
    writer.add_context_length(cfg.max_seq_len)
    writer.add_embedding_length(cfg.dim)
    writer.add_block_count(cfg.n_layers)
    writer.add_feed_forward_length(cfg.hidden_dim)
    writer.add_rope_dimension_count(head_dim)
    writer.add_rope_freq_base(float(cfg.rope_theta))
    writer.add_head_count(cfg.n_heads)
    writer.add_head_count_kv(cfg.n_kv_heads)
    writer.add_key_length(head_dim)
    writer.add_value_length(head_dim)
    writer.add_layer_norm_rms_eps(float(cfg.rms_norm_eps))

    tok = BPETokenizer()
    tok.load(tokenizer_path)

    if tok.vocab_size != cfg.vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size ({tok.vocab_size}) does not match {version} config ({cfg.vocab_size})."
        )

    tokens, merges, token_types, pre_name = tok.get_gguf_bpe_data()

    writer.add_vocab_size(tok.vocab_size)
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre(pre_name)
    writer.add_token_list(tokens)
    writer.add_token_types(token_types)
    if merges:
        writer.add_token_merges(merges)

    writer.add_bos_token_id(tok.bos_token_id)
    writer.add_eos_token_id(tok.eos_token_id)
    writer.add_unk_token_id(tok.unk_token_id)
    writer.add_pad_token_id(tok.pad_token_id)
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)

    print(
        f"Tokenizer exported: model='gpt2', pre='{pre_name}', vocab={len(tokens):,}, "
        f"merges={len(merges):,}, bos={tok.bos_token_id}, eos={tok.eos_token_id}, "
        f"pad={tok.pad_token_id}, unk={tok.unk_token_id}"
    )

    # Expand fused projections (`wqkv` -> q/k/v, `w13` -> gate/up) into standard GGUF tensors
    expanded_state: Dict[str, torch.Tensor] = {}
    for key, tensor in merged_state.items():
        clean_key = key.replace("_orig_mod.", "")
        if clean_key.endswith(".attention.wqkv.weight") or clean_key.endswith(".attention.wqkv.linear.weight"):
            prefix = clean_key.split(".attention.wqkv.")[0]
            q_w, k_w, v_w = tensor.split((q_dim, kv_dim, kv_dim), dim=0)
            expanded_state[f"{prefix}.attention.wq.weight"] = q_w
            expanded_state[f"{prefix}.attention.wk.weight"] = k_w
            expanded_state[f"{prefix}.attention.wv.weight"] = v_w
        elif clean_key.endswith(".feed_forward.w13.weight") or clean_key.endswith(".feed_forward.w13.linear.weight"):
            prefix = clean_key.split(".feed_forward.w13.")[0]
            w1_w, w3_w = tensor.chunk(2, dim=0)
            expanded_state[f"{prefix}.feed_forward.w1.weight"] = w1_w
            expanded_state[f"{prefix}.feed_forward.w3.weight"] = w3_w
        else:
            expanded_state[clean_key] = tensor

    tensor_map = {
        "tok_embeddings.weight": "token_embd.weight",
        "norm.weight": "output_norm.weight",
        "output.weight": "output.weight",
    }

    for i in range(cfg.n_layers):
        tensor_map[f"layers.{i}.attention.wq.weight"] = f"blk.{i}.attn_q.weight"
        tensor_map[f"layers.{i}.attention.wk.weight"] = f"blk.{i}.attn_k.weight"
        tensor_map[f"layers.{i}.attention.wv.weight"] = f"blk.{i}.attn_v.weight"
        tensor_map[f"layers.{i}.attention.wo.weight"] = f"blk.{i}.attn_output.weight"
        tensor_map[f"layers.{i}.feed_forward.w1.weight"] = f"blk.{i}.ffn_gate.weight"
        tensor_map[f"layers.{i}.feed_forward.w2.weight"] = f"blk.{i}.ffn_down.weight"
        tensor_map[f"layers.{i}.feed_forward.w3.weight"] = f"blk.{i}.ffn_up.weight"
        tensor_map[f"layers.{i}.attention_norm.weight"] = f"blk.{i}.attn_norm.weight"
        tensor_map[f"layers.{i}.ffn_norm.weight"] = f"blk.{i}.ffn_norm.weight"

        if cfg.qk_norm:
            tensor_map[f"layers.{i}.attention.q_norm.weight"] = f"blk.{i}.attn_q_norm.weight"
            tensor_map[f"layers.{i}.attention.k_norm.weight"] = f"blk.{i}.attn_k_norm.weight"

        # LoRA-wrapped linear key aliases
        tensor_map[f"layers.{i}.attention.wq.linear.weight"] = f"blk.{i}.attn_q.weight"
        tensor_map[f"layers.{i}.attention.wk.linear.weight"] = f"blk.{i}.attn_k.weight"
        tensor_map[f"layers.{i}.attention.wv.linear.weight"] = f"blk.{i}.attn_v.weight"
        tensor_map[f"layers.{i}.attention.wo.linear.weight"] = f"blk.{i}.attn_output.weight"
        tensor_map[f"layers.{i}.feed_forward.w1.linear.weight"] = f"blk.{i}.ffn_gate.weight"
        tensor_map[f"layers.{i}.feed_forward.w2.linear.weight"] = f"blk.{i}.ffn_down.weight"
        tensor_map[f"layers.{i}.feed_forward.w3.linear.weight"] = f"blk.{i}.ffn_up.weight"

    target_np_dtype = np.float16 if outtype == "f16" else np.float32
    written_tensors = set()

    print("Converting and writing tensors...")
    for key, tensor in expanded_state.items():
        if key not in tensor_map:
            if not key.endswith("lora_A.weight") and not key.endswith("lora_B.weight") and "scaling" not in key:
                print(f"Warning: Skipping unmapped tensor {key}")
            continue

        gguf_name = tensor_map[key]
        t = tensor.detach().cpu().to(torch.float32)

        if use_neox_rope:
            if gguf_name.endswith(".attn_q.weight"):
                t = permute_interleaved_to_neox_linear(t, cfg.n_heads)
            elif gguf_name.endswith(".attn_k.weight"):
                t = permute_interleaved_to_neox_linear(t, cfg.n_kv_heads)
            elif gguf_name.endswith(".attn_q_norm.weight") or gguf_name.endswith(".attn_k_norm.weight"):
                t = permute_interleaved_to_neox_norm(t)

        if t.ndim == 1:
            data = t.numpy().astype(np.float32)
        else:
            data = t.numpy().astype(target_np_dtype)

        writer.add_tensor(gguf_name, data)
        written_tensors.add(gguf_name)

    if cfg.qk_norm:
        expected_q_norms = {f"blk.{i}.attn_q_norm.weight" for i in range(cfg.n_layers)}
        expected_k_norms = {f"blk.{i}.attn_k_norm.weight" for i in range(cfg.n_layers)}
        missing = (expected_q_norms | expected_k_norms) - written_tensors
        if missing:
            raise RuntimeError(f"Missing expected QK-Norm tensors in checkpoint: {sorted(missing)[:4]}")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"Success! Wrote {len(written_tensors)} tensors to {out_file}")


def main():
    parser = argparse.ArgumentParser(description="Export EmsyAI V2/V3/V4/V5/V5-Compact checkpoints to faithful GGUF")
    parser.add_argument("--base", type=str, required=True, help="Path to base PyTorch checkpoint (.pt)")
    parser.add_argument("--lora", type=str, default=None, help="Optional LoRA checkpoint (.pt) to merge")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--tokenizer", type=str, default="dataset/tokenizer_v5.json")
    parser.add_argument("--out", type=str, default="emsyai-v5-f16.gguf")
    parser.add_argument("--version", type=str, default="v5", choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument("--outtype", type=str, default="f16", choices=["f16", "f32"])
    parser.add_argument("--name", type=str, default=None, help="Optional GGUF model name metadata")
    args = parser.parse_args()

    if not os.path.exists(args.base):
        raise FileNotFoundError(f"Base checkpoint not found: {args.base}")
    if args.lora and not os.path.exists(args.lora):
        raise FileNotFoundError(f"LoRA checkpoint not found: {args.lora}")
    if not os.path.exists(args.tokenizer):
        raise FileNotFoundError(f"Tokenizer not found: {args.tokenizer}")

    merged = load_and_merge(args.base, args.lora, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha)
    export_to_gguf(merged, args.tokenizer, args.out, args.version, outtype=args.outtype, model_name=args.name)


if __name__ == "__main__":
    main()

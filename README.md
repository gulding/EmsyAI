# EmsyAI

[![Hugging Face Model](https://img.shields.io/badge/🤗%20Hugging%20Face-EmsyAI--V4-yellow)](https://huggingface.co/gulding/EmsyAI)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

![gguf](https://img.shields.io/badge/gguf-lightgrey) ![llama.cpp](https://img.shields.io/badge/llama.cpp-lightgrey) ![ollama](https://img.shields.io/badge/ollama-lightgrey) ![pytorch](https://img.shields.io/badge/pytorch-lightgrey) ![lora](https://img.shields.io/badge/lora-lightgrey) ![from-scratch](https://img.shields.io/badge/from--scratch-lightgrey) ![educational](https://img.shields.io/badge/educational-lightgrey)

EmsyAI is a from-scratch decoder-only language model built in PyTorch to understand the full LLM stack locally on a single consumer GPU (RTX 3060 12 GB): tokenizer training, sharded data preparation and decontamination, transformer architecture, pretraining, LoRA/full SFT, evaluation, and GGUF export for Ollama / `llama.cpp`.

**Current released weights:** EmsyAI V4 (196.7M, on Hugging Face).  
**Current codebase:** EmsyAI V5 & V5-Compact architecture, Rust BPE tokenizer, sharded data pipeline, WSD trainer, eval suite, and GGUF exporter (implemented and verified; pretraining next).

## Architecture Evolution

| Specification | V3 (Titan) | V4 (Released) | V5-Compact (Ready) | V5 (Ready) |
|---|---|---|---|---|
| Parameters | 153.8M | 196.7M (+2.3M LoRA) | 137.9M | 213.2M |
| Vocab Size | 16,000 | 16,000 | 32,000 (Rust BPE) | 32,000 (Rust BPE) |
| Context Window | 4,096 | 4,096 | 4,096 (Stage-1 1024 -> 4096) | 4,096 (Stage-1 1024 -> 4096) |
| Hidden Dim / Layers | 896 / 16 | 1,024 / 16 | 768 / 18 | 1,024 / 16 |
| Attention | GQA (14Q / 2KV) | GQA (16Q / 4KV) | GQA (12Q / 4KV) + QK-Norm | GQA (16Q / 4KV) + QK-Norm |
| FFN (SwiGLU) | 2,560 | 2,816 | 2,048 (fused `w13`) | 2,816 (fused `w13`) |
| RoPE Theta | 50,000 | 50,000 | 500,000 (doc-reset) | 500,000 (doc-reset) |
| Training Tokens | ~150M | 1.96B | 2B–4B target (65/25/10 mix) | 2B–3B target (65/25/10 mix) |
| Validation Perplexity | ~14.2 | 5.86 | Pending training | Pending training |

## V4 Pretraining Hardware & Results

Pretrained on 1x NVIDIA RTX 3060 (12 GB VRAM) using mixed-precision BF16/FP16 and AdamW with cosine decay for 15,000 steps (1.96B tokens), finishing at a 20-batch validation perplexity of 5.86. Full step log in [TRAINING_LOG_V4.md](TRAINING_LOG_V4.md).

![V4 Training Curve](v4_training_curve.png)

## V4 Evaluation & Data Contamination

After pretraining, V4 was instruction-tuned using LoRA on ~20k `CodeAlpaca` examples (`[USER]` / `[MODEL]` format).

**HumanEval pass@1:** `0.0%` *(expected baseline at 196M parameters)*

Before fine-tuning, auditing `CodeAlpaca` with a 13-gram exact-match check found 1,644 sequences overlapping HumanEval test logic. Despite that overlap in the SFT set, V4 still scored 0.0%, confirming it did not memorize the benchmark.

### Sample V4 Output

**Prompt:**
```text
[USER]
Write a python function to check if a number is even.
[MODEL]
```

**Completion (EmsyAI V4):**
```python
def is_even(num):
    if num % 2 == 0:
        return True
    else:
        return False
```

## Running V4 Locally (Ollama)

Because `.gguf` weights are too large for GitHub, pull them from Hugging Face first:

```bash
git clone https://github.com/gulding/EmsyAI.git
cd EmsyAI

huggingface-cli download gulding/EmsyAI emsyai-v4-instruct-f32.gguf --local-dir .

ollama create emsyai-v4 -f Modelfile
ollama run emsyai-v4
```

## V5 Pipeline & Upgrades

Every major bottleneck and bug found after V4 has been addressed and numerically verified in `scripts/verify_model.py` (11 checks):

- **Model architecture (`src/emsyai/model/`):**
  - Per-head QK-Norm (`RMSNorm(head_dim)` before RoPE), RoPE `theta = 500,000`, `dropout = 0.0`, fused `F.rms_norm`, and fused `wqkv` / `w13` projections (`0.00e+00` numerical diff vs. unfused; splits cleanly on GGUF export).
  - Protected `complex64` `freqs_cis` buffer across `.bfloat16()` / `.half()` casts, plus opt-in gradient checkpointing (`--grad-checkpoint`).
  - Document-aware packing (`src/emsyai/model/packing.py`): block-diagonal causal mask, per-document RoPE `position_ids` reset to 0 after every `<|eos|>`, and `-100` target masking at `<|eos|>` positions to eliminate cross-document loss leakage.
- **Tokenizer (`src/emsyai/tokenizer.py`, `scripts/train_tokenizer_v5.py`):**
  - Added a fast Rust `tokenizers` ByteLevel BPE backend (Qwen2 pre-tokenizer regex, non-colliding special IDs including `<think>` and `</think>`, raw special-token isolation) while keeping legacy pure-Python BPE support for V2–V4.
  - Trained `dataset/tokenizer_v5.json` (32,000 vocab) on 200 MB of FineWeb-Edu + CodeParrot-Clean in 29.3s (only 8 unused learned merges across 200M tokens; 4.29 bytes/tok).
- **Sharded data & annealing (`scripts/prepare_v5_data.py`):**
  - Streams a 3-way pretraining mix (**65% FineWeb-Edu / 25% CodeParrot-Clean / 10% Cosmopedia-v2**) at ~1.18M tok/s into resumable 100M-token `uint16` shards with a disjoint `val.bin` split and HumanEval 13-gram decontamination.
  - Supports `--mode anneal` (40% FineWeb-Edu `int_score >= 4` / 35% Cosmopedia-v2 / 25% CodeParrot-Clean) for Stage-2 cooldown.
- **Training speed & WSD schedule (`src/emsyai/training/train_v5.py`):**
  - Warmup–Stable–Decay (WSD) LR schedule (`--phase full|stable|decay`, peak `6e-4`), chunked LM-head cross-entropy (`--chunked-ce 1024`, saving ~0.9 GB VRAM), fused CUDA AdamW, pinned `uint16` H2D transfers, zero micro-step `.item()` sync stalls, CPU-mapped `--resume`, and fixed `Tok/sec` logging.
  - Supports `--compile` + block-sparse `--attn-backend flex` (FlexAttention) via `Dockerfile.train` / `scripts/run_docker_train.ps1` (PyTorch 2.6 + CUDA 12.4 + Triton under Docker Desktop / WSL2).
  - Measured eager Windows RTX 3060 throughput: **10,971 tok/s** (`v5_compact`, 137.9M, `T=1024 B=8`, 10.25 GB) and **6,959 tok/s** (`v5`, 213.2M, `T=1024 B=6`, 10.85 GB).
- **Evaluation & GGUF fidelity (`scripts/eval_v5.py`, `scripts/export_gguf.py`):**
  - Batched causal zero-shot benchmark suite (6.4x faster than `B=1`): held-out Val Loss/PPL/BPB, HellaSwag, ARC-Easy, PIQA, and LAMBADA.
  - `export_gguf.py` now writes `rope.freq_base`, `tokenizer.ggml.model = "gpt2"` + ordered BPE merges + `tokenizer.ggml.pre`, `qwen3` QK-Norm tensors (`attn_q_norm` / `attn_k_norm`), and exact interleaved-to-NEOX RoPE weight permutation for V5/V5-Compact.

## V5 Workflow Commands

```powershell
# 1. Verify model, packing, chunked CE, batched eval, WSD schedule, and GGUF export (11 checks)
uv run python scripts/verify_model.py

# 2. Build 2B pretraining shards (65/25/10) + 250M Stage-2 annealing shards
uv run python scripts/prepare_v5_data.py --mode pretrain --target-tokens 2000000000
uv run python scripts/prepare_v5_data.py --mode anneal --target-tokens 250000000

# 3a. Train Stage 1 with Triton torch.compile + FlexAttention via Docker/WSL2
.\scripts\run_docker_train.ps1 --config v5_compact --phase stable --seq-len 1024 --micro-batch-size 8 --grad-accum 16 --max-steps 22000

# 3b. Or train natively on Windows (eager SDPA)
uv run python src/emsyai/training/train_v5.py --config v5_compact --phase stable --seq-len 1024 --micro-batch-size 8 --grad-accum 16 --max-steps 22000

# 4. Stage-2 WSD cooldown + 4096 context extension on annealing shards
.\scripts\run_docker_train.ps1 --config v5_compact --resume --reset-loader --phase decay --data-dir dataset/v5_anneal --seq-len 4096 --micro-batch-size 1 --grad-accum 32 --max-steps 24000

# 5. Evaluate checkpoint (Val BPB + HellaSwag + ARC-Easy + PIQA + LAMBADA)
uv run python scripts/eval_v5.py --checkpoint checkpoints_v5/best_model.pt --version v5_compact --limit 500 --out-json eval_v5.json

# 6. Export to GGUF (qwen3 architecture with QK-Norm, RoPE 500k, and GPT-2/Qwen2 BPE merges)
uv run python scripts/export_gguf.py --base checkpoints_v5/best_model.pt --tokenizer dataset/tokenizer_v5.json --version v5_compact --outtype f16 --out emsyai-v5-compact-f16.gguf
```

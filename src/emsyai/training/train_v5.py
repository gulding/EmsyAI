import argparse
import hashlib
import importlib.util
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW

from emsyai.config import MODEL_CONFIGS
from emsyai.model.packing import (
    build_document_packing_tensors,
    chunked_lm_head_cross_entropy_backward,
)
from emsyai.model.transformer import EmsyAIModel
from emsyai.tokenizer import BPETokenizer
from emsyai.training.evaluate import evaluate_loss_and_perplexity, generate_sample


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_lr(
    step: int,
    max_steps: int,
    warmup_steps: int,
    max_lr: float,
    min_lr: float = 1e-5,
    schedule: str = "wsd",
    phase: str = "full",
    decay_steps: int = 0,
    phase_start_step: int = 0,
) -> float:
    """
    Learning rate schedules:
      - `wsd` (Warmup-Stable-Decay, default):
          * `phase="stable"`: linear warmup then constant `max_lr` indefinitely.
          * `phase="decay"`: 1-sqrt cooldown from `max_lr` to `min_lr` over `[phase_start_step, max_steps]`.
          * `phase="full"`: warmup -> constant plateau -> 1-sqrt cooldown over final `decay_steps`.
      - `cosine`: standard linear warmup + cosine decay over `[0, max_steps]`.
    """
    if schedule == "cosine":
        if step < warmup_steps:
            return max_lr * (step + 1) / max(warmup_steps, 1)
        if step >= max_steps:
            return min_lr
        decay_ratio = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return min_lr + coeff * (max_lr - min_lr)

    # WSD schedule
    if phase == "decay":
        total_decay = max(max_steps - phase_start_step, 1)
        progress = min(max((step - phase_start_step) / total_decay, 0.0), 1.0)
        return min_lr + (max_lr - min_lr) * (1.0 - math.sqrt(progress))

    if step < warmup_steps:
        return max_lr * (step + 1) / max(warmup_steps, 1)

    if phase == "stable":
        return max_lr

    # phase == "full"
    eff_decay = max(decay_steps, 1)
    decay_start = max(warmup_steps, max_steps - eff_decay)
    if step < decay_start:
        return max_lr
    if step >= max_steps:
        return min_lr
    progress = (step - decay_start) / max(max_steps - decay_start, 1)
    return min_lr + (max_lr - min_lr) * (1.0 - math.sqrt(progress))


class ShardedTokenLoader:
    """
    Deterministic, resumable sharded uint16 token loader with epoch-level shard shuffling,
    within-shard chunk shuffling, and pinned uint16 staging buffers (4x less PCIe traffic).
    """

    def __init__(
        self,
        shard_paths: List[str],
        seq_len: int,
        batch_size: int,
        seed: int = 42,
        shuffle: bool = True,
        pin_memory: bool = False,
    ):
        if not shard_paths:
            raise ValueError("ShardedTokenLoader requires at least one shard file.")
        self.shard_paths = list(shard_paths)
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.pin_memory = pin_memory

        self.shard_lengths = [len(np.memmap(p, dtype=np.uint16, mode="r")) for p in self.shard_paths]
        self.total_tokens = sum(self.shard_lengths)

        self.epoch = 0
        self.shard_pos = 0
        self.chunk_pos = 0

        self._shard_order: List[int] = []
        self._active_mmap: Optional[np.memmap] = None
        self._chunk_order: Optional[np.ndarray] = None

        self._init_epoch(self.epoch)
        self._load_shard(self.shard_pos)

    def _init_epoch(self, epoch: int):
        self.epoch = epoch
        order = list(range(len(self.shard_paths)))
        if self.shuffle:
            rng = np.random.default_rng(self.seed + epoch * 10007)
            rng.shuffle(order)
        self._shard_order = order

    def _load_shard(self, shard_pos: int):
        self.shard_pos = shard_pos
        shard_idx = self._shard_order[self.shard_pos]
        path = self.shard_paths[shard_idx]
        self._active_mmap = np.memmap(path, dtype=np.uint16, mode="r")

        num_chunks = (len(self._active_mmap) - 1) // self.seq_len
        if num_chunks <= 0:
            raise ValueError(
                f"Shard {path} ({len(self._active_mmap)} tokens) is shorter than seq_len+1 ({self.seq_len + 1})."
            )

        indices = np.arange(num_chunks, dtype=np.int64)
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self.epoch * 100003 + shard_idx * 977)
            rng.shuffle(indices)
        self._chunk_order = indices

    def state_dict(self) -> Dict:
        return {
            "epoch": self.epoch,
            "shard_pos": self.shard_pos,
            "chunk_pos": self.chunk_pos,
            "seq_len": self.seq_len,
            "seed": self.seed,
        }

    def load_state_dict(self, state: Dict):
        self.epoch = int(state.get("epoch", 0))
        self.shard_pos = int(state.get("shard_pos", 0)) % len(self.shard_paths)
        self._init_epoch(self.epoch)
        self._load_shard(self.shard_pos)
        saved_chunk_pos = int(state.get("chunk_pos", 0))
        self.chunk_pos = saved_chunk_pos if saved_chunk_pos < len(self._chunk_order) else 0

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        xs = np.empty((self.batch_size, self.seq_len), dtype=np.uint16)
        ys = np.empty((self.batch_size, self.seq_len), dtype=np.uint16)

        for b in range(self.batch_size):
            if self.chunk_pos >= len(self._chunk_order):
                self.chunk_pos = 0
                next_shard_pos = self.shard_pos + 1
                if next_shard_pos >= len(self._shard_order):
                    self._init_epoch(self.epoch + 1)
                    next_shard_pos = 0
                self._load_shard(next_shard_pos)

            chunk_idx = int(self._chunk_order[self.chunk_pos])
            self.chunk_pos += 1
            start = chunk_idx * self.seq_len
            window = self._active_mmap[start : start + self.seq_len + 1]
            xs[b] = window[:-1]
            ys[b] = window[1:]

        tx = torch.from_numpy(xs)
        ty = torch.from_numpy(ys)
        if self.pin_memory:
            tx = tx.pin_memory()
            ty = ty.pin_memory()
        return tx, ty


def fixed_val_batches(val_path: str, seq_len: int, batch_size: int, max_batches: int):
    """Yields deterministic, non-overlapping validation batches from `val.bin`."""
    mmap = np.memmap(val_path, dtype=np.uint16, mode="r")
    num_chunks = (len(mmap) - 1) // seq_len
    total_batches = min(max_batches, num_chunks // batch_size)
    for bi in range(total_batches):
        xs = np.empty((batch_size, seq_len), dtype=np.int64)
        ys = np.empty((batch_size, seq_len), dtype=np.int64)
        for b in range(batch_size):
            start = (bi * batch_size + b) * seq_len
            window = mmap[start : start + seq_len + 1].astype(np.int64)
            xs[b] = window[:-1]
            ys[b] = window[1:]
        yield torch.from_numpy(xs), torch.from_numpy(ys)


def discover_dataset(data_dir: str, tokenizer_sha: str):
    """Load sharded dataset manifest or fall back to a single .bin file with explicit warnings."""
    manifest_path = os.path.join(data_dir, "manifest.json")
    if os.path.isdir(data_dir) and os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        if manifest.get("tokenizer_sha256") and manifest["tokenizer_sha256"] != tokenizer_sha:
            raise ValueError(
                f"Tokenizer mismatch! Dataset manifest in {data_dir} was built with tokenizer "
                f"sha256={manifest['tokenizer_sha256'][:12]}, but current tokenizer is {tokenizer_sha[:12]}."
            )

        train_shards = [
            os.path.join(data_dir, s["file"])
            for s in manifest.get("train_shards", [])
            if os.path.exists(os.path.join(data_dir, s["file"]))
        ]
        val_info = manifest.get("val")
        val_path = os.path.join(data_dir, val_info["file"]) if val_info else None
        if val_path and not os.path.exists(val_path):
            val_path = None
        val_bytes_per_tok = None
        if val_info and val_info.get("utf8_bytes") and val_info.get("tokens"):
            val_bytes_per_tok = val_info["utf8_bytes"] / val_info["tokens"]
        return train_shards, val_path, val_bytes_per_tok, manifest

    if os.path.isfile(data_dir):
        print(f"Warning: Loading legacy single binary file {data_dir} (no manifest/val split).")
        return [data_dir], None, None, None

    raise FileNotFoundError(
        f"Dataset not found at {data_dir}. Run `uv run python scripts/prepare_v5_data.py` first."
    )


def save_checkpoint(
    path: str,
    step: int,
    model: EmsyAIModel,
    optimizer: AdamW,
    scaler: torch.amp.GradScaler,
    tokens_seen: int,
    loss: float,
    val_loss: Optional[float],
    best_val_loss: float,
    lr: float,
    tokenizer_sha: str,
    config_name: str,
    eos_id: int,
    seq_len: int,
    loader_state: Dict,
):
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    tmp_path = path + ".tmp"
    torch.save(
        {
            "step": step,
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "tokens_seen": tokens_seen,
            "loss": loss,
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
            "lr": lr,
            "tokenizer_sha256": tokenizer_sha,
            "config_name": config_name,
            "vocab_size": raw_model.vocab_size,
            "eos_token_id": eos_id,
            "seq_len": seq_len,
            "loader_state": loader_state,
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


def main():
    parser = argparse.ArgumentParser(
        description="Train EmsyAI-v5 / v5_compact with WSD schedule, sharded data, document-aware packing, FlexAttention, and torch.compile"
    )
    parser.add_argument("--config", type=str, default="v5", choices=["v5", "v5_compact"], help="Model size: v5 (213M) or v5_compact (~138M)")
    parser.add_argument("--data-dir", type=str, default=os.path.join("dataset", "v5_shards"))
    parser.add_argument("--tokenizer", type=str, default=os.path.join("dataset", "tokenizer_v5.json"))
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints_v5")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest compatible checkpoint")
    parser.add_argument("--reset-loader", action="store_true", help="Reset dataloader position on --resume (useful when switching to Stage-2 annealing shards)")
    parser.add_argument("--seq-len", type=int, default=1024, help="Stage-1 default 1024 (fastest on RTX 3060); use 4096 in Stage-2 decay")
    parser.add_argument("--micro-batch-size", type=int, default=6, help="6 at T=1024, 2-3 at T=2048, 1 at T=4096")
    parser.add_argument("--grad-accum", type=int, default=22, help="Grad accum steps (default 22 * 6 * 1024 = 135,168 tok/step)")
    parser.add_argument("--max-steps", type=int, default=14800, help="Total optimizer steps (~2.0B tokens at 135,168 tok/step)")
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--lr-schedule", type=str, default="wsd", choices=["wsd", "cosine"])
    parser.add_argument("--phase", type=str, default="full", choices=["full", "stable", "decay"], help="WSD phase: full (warmup+stable+decay), stable (hold peak LR), decay (cooldown from resume step)")
    parser.add_argument("--decay-frac", type=float, default=0.15, help="Fraction of max_steps used for WSD cooldown when phase=full")
    parser.add_argument("--decay-steps", type=int, default=0, help="Explicit WSD cooldown steps (overrides --decay-frac if > 0)")
    parser.add_argument("--max-lr", type=float, default=6e-4, help="Peak LR (QK-Norm supports 5e-4..6e-4 cleanly)")
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--pack-mode", type=str, default="doc_aware", choices=["doc_aware", "causal"])
    parser.add_argument("--attn-backend", type=str, default="sdpa", choices=["sdpa", "flex"], help="sdpa (Windows/Linux) or flex (block-sparse FlexAttention, requires Triton/Linux)")
    parser.add_argument("--compile", action="store_true", help="Compile transformer trunk with torch.compile + Triton (Linux/WSL2/Docker)")
    parser.add_argument("--chunked-ce", type=int, default=1024, help="Chunk size for LM-head cross-entropy (~0.9GB VRAM saved; 0 disables)")
    parser.add_argument("--grad-checkpoint", action="store_true", help="Enable activation checkpointing")
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=40)
    parser.add_argument("--sample-interval", type=int, default=1000)
    parser.add_argument("--checkpoint-interval", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = MODEL_CONFIGS[args.config]
    if args.seq_len > cfg.max_seq_len:
        raise ValueError(f"--seq-len {args.seq_len} exceeds {args.config} max_seq_len ({cfg.max_seq_len}).")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    has_triton = importlib.util.find_spec("triton") is not None
    use_compile = args.compile
    attn_backend = args.attn_backend

    if use_compile and not has_triton:
        print(
            "WARNING: --compile requested, but Triton is not installed in this Python environment "
            "(standard on native Windows). Falling back to eager mode. "
            "Use `scripts/run_docker_train.ps1` (WSL2/Docker) for Triton + torch.compile."
        )
        use_compile = False

    if attn_backend == "flex" and not has_triton:
        print(
            "WARNING: --attn-backend flex requires Triton (Linux/WSL2/Docker). "
            "Falling back to --attn-backend sdpa."
        )
        attn_backend = "sdpa"

    if not os.path.exists(args.tokenizer):
        raise FileNotFoundError(f"Tokenizer {args.tokenizer} not found. Run scripts/train_tokenizer_v5.py first.")

    tokenizer = BPETokenizer()
    tokenizer.load(args.tokenizer)
    tokenizer_sha = file_sha256(args.tokenizer)
    eos_id = tokenizer.eos_token_id
    print(f"Loaded tokenizer: backend={tokenizer.backend}, vocab={tokenizer.vocab_size:,}, eos_id={eos_id}")

    if tokenizer.vocab_size != cfg.vocab_size:
        raise ValueError(f"Tokenizer vocab_size ({tokenizer.vocab_size}) != {args.config} vocab_size ({cfg.vocab_size}).")

    train_shards, val_path, val_bytes_per_tok, _ = discover_dataset(args.data_dir, tokenizer_sha)
    train_loader = ShardedTokenLoader(
        train_shards,
        seq_len=args.seq_len,
        batch_size=args.micro_batch_size,
        seed=args.seed,
        shuffle=True,
        pin_memory=(device == "cuda"),
    )

    tokens_per_step = args.micro_batch_size * args.seq_len * args.grad_accum
    planned_tokens = args.max_steps * tokens_per_step
    planned_epochs = planned_tokens / max(train_loader.total_tokens, 1)
    decay_steps = args.decay_steps if args.decay_steps > 0 else max(1, int(args.max_steps * args.decay_frac))

    print(
        f"Dataset: {len(train_shards)} train shard(s), {train_loader.total_tokens:,} unique train tokens | "
        f"val={'yes' if val_path else 'NONE'}"
    )
    print(
        f"Schedule: config={args.config}, lr={args.lr_schedule}({args.phase}, peak={args.max_lr:.1e}, decay_steps={decay_steps}), "
        f"seq_len={args.seq_len}, micro_batch={args.micro_batch_size}, grad_accum={args.grad_accum} "
        f"({tokens_per_step:,} tok/step), max_steps={args.max_steps:,} -> {planned_tokens / 1e9:.2f}B tok ({planned_epochs:.2f} epochs)"
    )
    print(
        f"Runtime:  pack_mode={args.pack_mode}, attn={attn_backend}, compile={use_compile}, "
        f"chunked_ce={args.chunked_ce}, grad_ckpt={args.grad_checkpoint}"
    )
    if planned_epochs > 3.0:
        print(
            f"WARNING: Planned run is {planned_epochs:.1f} epochs over {train_loader.total_tokens:,} tokens. "
            f"Expect overfitting unless you prepare more shards or lower --max-steps."
        )

    model = EmsyAIModel(**cfg.__dict__).to(device)
    if args.grad_checkpoint:
        model.set_gradient_checkpointing(True)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Initialized EmsyAI-{args.config} ({n_params / 1e6:.1f}M params | dim={cfg.dim}, "
        f"layers={cfg.n_layers}, heads={cfg.n_heads}/{cfg.n_kv_heads}, vocab={cfg.vocab_size}, "
        f"fused_proj={cfg.fused_projections}, qk_norm={cfg.qk_norm}, rope_theta={cfg.rope_theta:g})"
    )

    param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
    decay_params = [p for p in param_dict.values() if p.dim() >= 2]
    nodecay_params = [p for p in param_dict.values() if p.dim() < 2]
    optimizer = AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.max_lr,
        betas=(0.9, 0.95),
        fused=(device == "cuda"),
    )

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16 and device == "cuda"))

    start_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")
    last_val_loss: Optional[float] = None

    if args.resume:
        checkpoints = [
            f for f in os.listdir(args.checkpoint_dir) if f.endswith(".pt") and f != "best_model.pt"
        ]
        if checkpoints:
            checkpoints.sort(key=lambda x: os.path.getmtime(os.path.join(args.checkpoint_dir, x)))
            latest_ckpt = os.path.join(args.checkpoint_dir, checkpoints[-1])
            print(f"Loading checkpoint {latest_ckpt}...")
            ckpt = torch.load(latest_ckpt, map_location="cpu", weights_only=False)

            ckpt_sha = ckpt.get("tokenizer_sha256")
            if ckpt_sha != tokenizer_sha:
                raise RuntimeError(
                    f"Refusing to resume {latest_ckpt}: checkpoint tokenizer_sha256={ckpt_sha} "
                    f"does not match current tokenizer {tokenizer_sha[:12]}."
                )
            ckpt_cfg = ckpt.get("config_name")
            if ckpt_cfg and ckpt_cfg != args.config:
                raise RuntimeError(
                    f"Refusing to resume {latest_ckpt}: checkpoint config={ckpt_cfg} != --config {args.config}."
                )

            state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model_state_dict"].items()}
            model.load_state_dict(state)
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scaler_state_dict" in ckpt:
                scaler.load_state_dict(ckpt["scaler_state_dict"])

            start_step = int(ckpt.get("step", 0))
            tokens_seen = int(ckpt.get("tokens_seen", 0))
            best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            if not args.reset_loader and "loader_state" in ckpt:
                train_loader.load_state_dict(ckpt["loader_state"])
            del ckpt, state
            if device == "cuda":
                torch.cuda.empty_cache()
            print(f"Resumed at step {start_step:,} ({tokens_seen:,} tokens seen, epoch {train_loader.epoch}).")
        else:
            print("No checkpoints found in checkpoint dir. Starting from scratch.")

    # Compile only the training trunk function so model.state_dict() stays clean and
    # eval/generate_sample never trigger dynamic-shape recompilation.
    forward_hidden_fn = torch.compile(model.forward_hidden) if use_compile else model.forward_hidden
    forward_full_fn = torch.compile(model.forward) if (use_compile and args.chunked_ce <= 0) else model.forward

    doc_aware = args.pack_mode == "doc_aware"
    causal_cache = (
        torch.tril(torch.ones((args.seq_len, args.seq_len), dtype=torch.bool, device=device)).unsqueeze(0)
        if (doc_aware and attn_backend == "sdpa")
        else None
    )
    t_idx_cache = (
        torch.arange(args.seq_len, device=device).unsqueeze(0).expand(args.micro_batch_size, args.seq_len)
        if doc_aware
        else None
    )
    zero_idx_cache = (
        torch.zeros((args.micro_batch_size, args.seq_len), dtype=torch.long, device=device)
        if doc_aware
        else None
    )
    metrics_path = os.path.join(args.checkpoint_dir, "metrics_v5.jsonl")

    print(f"\nStarting V5 training from step {start_step} to {args.max_steps}...")
    model.train()
    optimizer.zero_grad(set_to_none=True)

    t0 = time.perf_counter()
    tokens_since_log = 0
    lossf = 0.0
    phase_start_step = start_step
    lr = get_lr(
        start_step,
        args.max_steps,
        args.warmup_steps,
        args.max_lr,
        args.min_lr,
        schedule=args.lr_schedule,
        phase=args.phase,
        decay_steps=decay_steps,
        phase_start_step=phase_start_step,
    )
    step = start_step
    use_amp = device == "cuda"

    try:
        for step in range(start_step, args.max_steps):
            lr = get_lr(
                step,
                args.max_steps,
                args.warmup_steps,
                args.max_lr,
                args.min_lr,
                schedule=args.lr_schedule,
                phase=args.phase,
                decay_steps=decay_steps,
                phase_start_step=phase_start_step,
            )
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            loss_acc = torch.zeros((), device=device, dtype=torch.float32)

            for _ in range(args.grad_accum):
                x_cpu, y_cpu = train_loader.next_batch()
                x = x_cpu.to(device, non_blocking=True).long()
                y = y_cpu.to(device, non_blocking=True).long()

                attention_mask, position_ids, targets = build_document_packing_tensors(
                    x,
                    y,
                    eos_id=eos_id,
                    dtype=dtype,
                    doc_aware=doc_aware,
                    causal_mask=causal_cache,
                    t_idx=t_idx_cache,
                    zero_idx=zero_idx_cache,
                    attn_backend=attn_backend,
                )

                with torch.amp.autocast(device_type="cuda" if use_amp else "cpu", dtype=dtype, enabled=use_amp):
                    if args.chunked_ce > 0:
                        h, _ = forward_hidden_fn(x, attention_mask=attention_mask, position_ids=position_ids)
                        scaled_loss = chunked_lm_head_cross_entropy_backward(
                            h,
                            model.output,
                            targets,
                            chunk_size=args.chunked_ce,
                            loss_scale_div=args.grad_accum,
                            scaler=scaler,
                        )
                    else:
                        logits, _ = forward_full_fn(x, attention_mask=attention_mask, position_ids=position_ids)
                        loss = F.cross_entropy(
                            logits.view(-1, logits.size(-1)),
                            targets.view(-1),
                            ignore_index=-100,
                        )
                        scaled_loss = loss / args.grad_accum
                        scaler.scale(scaled_loss).backward()

                loss_acc += scaled_loss.detach().float()
                step_toks = x.numel()
                tokens_seen += step_toks
                tokens_since_log += step_toks

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            next_step = step + 1
            need_log = next_step % args.log_interval == 0 or step == start_step
            need_ckpt = next_step % args.checkpoint_interval == 0 or next_step == args.max_steps
            need_eval = val_path is not None and (next_step % args.eval_interval == 0 or next_step == args.max_steps)

            if need_log or need_ckpt or need_eval:
                lossf = float(loss_acc.item())

            if need_log:
                if device == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                dt = max(t1 - t0, 1e-6)
                tok_sec = tokens_since_log / dt
                tokens_since_log = 0
                t0 = t1

                mem_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if device == "cuda" else 0.0
                print(
                    f"Step {next_step:5d} | Loss: {lossf:.4f} | LR: {lr:.2e} | "
                    f"Tok/sec: {tok_sec:7.1f} | Mem: {mem_mb:.0f} MB | "
                    f"Epoch: {train_loader.epoch} | Tokens: {tokens_seen:,}"
                )
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(
                        json.dumps(
                            {
                                "step": next_step,
                                "train_loss": round(lossf, 5),
                                "lr": lr,
                                "tok_sec": round(tok_sec, 1),
                                "mem_mb": round(mem_mb, 1),
                                "epoch": train_loader.epoch,
                                "tokens_seen": tokens_seen,
                            }
                        )
                        + "\n"
                    )

            if need_eval:
                val_iter = fixed_val_batches(val_path, args.seq_len, args.micro_batch_size, args.eval_batches)
                val_loss, val_ppl, val_n_toks = evaluate_loss_and_perplexity(
                    model,
                    val_iter,
                    device=device,
                    max_batches=args.eval_batches,
                    eos_id=eos_id,
                    doc_aware=doc_aware,
                    dtype=dtype,
                )
                last_val_loss = val_loss
                bpb_str = ""
                val_bpb = None
                if val_bytes_per_tok:
                    val_bpb = (val_loss / math.log(2.0)) / val_bytes_per_tok
                    bpb_str = f" | Val BPB: {val_bpb:.4f}"

                print(
                    f"  [VAL step {next_step}] Val Loss: {val_loss:.4f} | "
                    f"Val PPL: {val_ppl:.2f}{bpb_str} ({val_n_toks:,} tokens)"
                )
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(
                        json.dumps(
                            {
                                "step": next_step,
                                "val_loss": round(val_loss, 5),
                                "val_ppl": round(val_ppl, 3),
                                "val_bpb": round(val_bpb, 5) if val_bpb is not None else None,
                                "val_tokens": val_n_toks,
                                "tokens_seen": tokens_seen,
                            }
                        )
                        + "\n"
                    )

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_path = os.path.join(args.checkpoint_dir, "best_model.pt")
                    save_checkpoint(
                        best_path,
                        next_step,
                        model,
                        optimizer,
                        scaler,
                        tokens_seen,
                        lossf,
                        last_val_loss,
                        best_val_loss,
                        lr,
                        tokenizer_sha,
                        args.config,
                        eos_id,
                        args.seq_len,
                        train_loader.state_dict(),
                    )
                    print(f"  Saved new best checkpoint to {best_path} (val_loss={val_loss:.4f})")

                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

            if args.sample_interval > 0 and next_step % args.sample_interval == 0:
                generate_sample(model, tokenizer, device, prompt="def is_palindrome(s: str) -> bool:\n")
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

            if need_ckpt:
                ckpt_path = os.path.join(args.checkpoint_dir, f"model_step_{next_step}.pt")
                save_checkpoint(
                    ckpt_path,
                    next_step,
                    model,
                    optimizer,
                    scaler,
                    tokens_seen,
                    lossf,
                    last_val_loss,
                    best_val_loss,
                    lr,
                    tokenizer_sha,
                    args.config,
                    eos_id,
                    args.seq_len,
                    train_loader.state_dict(),
                )
                print(f"Saved V5 checkpoint to {ckpt_path}\n")
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

    except KeyboardInterrupt:
        print("\n[INTERRUPTED] Caught Ctrl+C! Saving emergency checkpoint...")
        ckpt_path = os.path.join(args.checkpoint_dir, "model_interrupted.pt")
        save_checkpoint(
            ckpt_path,
            step,
            model,
            optimizer,
            scaler,
            tokens_seen,
            lossf,
            last_val_loss,
            best_val_loss,
            lr,
            tokenizer_sha,
            args.config,
            eos_id,
            args.seq_len,
            train_loader.state_dict(),
        )
        print(f"Emergency checkpoint saved to {ckpt_path}. Safe to close.")


if __name__ == "__main__":
    main()

import argparse
import hashlib
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW

from emsyai.config import V5_CONFIG
from emsyai.model.packing import build_document_packing_tensors
from emsyai.model.transformer import EmsyAIModel
from emsyai.tokenizer import BPETokenizer
from emsyai.training.evaluate import evaluate_loss_and_perplexity, generate_sample


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_lr(step: int, max_steps: int, warmup_steps: int, max_lr: float, min_lr: float = 1e-5) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(warmup_steps, 1)
    if step >= max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


class ShardedTokenLoader:
    """
    Deterministic, resumable sharded uint16 token loader with epoch-level shard shuffling
    and within-shard chunk shuffling.
    """

    def __init__(
        self,
        shard_paths: List[str],
        seq_len: int,
        batch_size: int,
        seed: int = 42,
        shuffle: bool = True,
    ):
        if not shard_paths:
            raise ValueError("ShardedTokenLoader requires at least one shard file.")
        self.shard_paths = list(shard_paths)
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle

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

        # Each sequence needs seq_len + 1 tokens (x and 1-shifted y); step by seq_len
        num_chunks = (len(self._active_mmap) - 1) // self.seq_len
        if num_chunks <= 0:
            raise ValueError(f"Shard {path} ({len(self._active_mmap)} tokens) is shorter than seq_len+1 ({self.seq_len + 1}).")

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
        if saved_chunk_pos < len(self._chunk_order):
            self.chunk_pos = saved_chunk_pos
        else:
            self.chunk_pos = 0

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        xs = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
        ys = np.empty((self.batch_size, self.seq_len), dtype=np.int64)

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
            window = self._active_mmap[start : start + self.seq_len + 1].astype(np.int64)
            xs[b] = window[:-1]
            ys[b] = window[1:]

        return torch.from_numpy(xs), torch.from_numpy(ys)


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
    eos_id: int,
    seq_len: int,
    loader_state: Dict,
):
    tmp_path = path + ".tmp"
    torch.save(
        {
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "tokens_seen": tokens_seen,
            "loss": loss,
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
            "lr": lr,
            "tokenizer_sha256": tokenizer_sha,
            "vocab_size": model.vocab_size,
            "eos_token_id": eos_id,
            "seq_len": seq_len,
            "loader_state": loader_state,
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


def main():
    parser = argparse.ArgumentParser(description="Train EmsyAI-v5 with sharded data, document-aware packing, and held-out validation")
    parser.add_argument("--data-dir", type=str, default=os.path.join("dataset", "v5_shards"))
    parser.add_argument("--tokenizer", type=str, default=os.path.join("dataset", "tokenizer_v5.json"))
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints_v5")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest compatible checkpoint")
    parser.add_argument("--seq-len", type=int, default=2048, help="Training context window (default: 2048; extend to 4096 at end)")
    parser.add_argument("--micro-batch-size", type=int, default=2, help="Micro-batch size per forward pass (2 at T=2048, 4 at T=1024, 1 at T=4096)")
    parser.add_argument("--grad-accum", type=int, default=32, help="Gradient accumulation steps (default: 32 -> 131,072 tok/step)")
    parser.add_argument("--max-steps", type=int, default=15258, help="Total optimizer steps (~2.0B tokens at 131,072 tok/step)")
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--max-lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--pack-mode", type=str, default="doc_aware", choices=["doc_aware", "causal"], help="Attention packing mode")
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=40)
    parser.add_argument("--sample-interval", type=int, default=1000)
    parser.add_argument("--checkpoint-interval", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.seq_len > V5_CONFIG.max_seq_len:
        raise ValueError(f"--seq-len {args.seq_len} exceeds V5_CONFIG.max_seq_len ({V5_CONFIG.max_seq_len}).")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if not os.path.exists(args.tokenizer):
        raise FileNotFoundError(f"Tokenizer {args.tokenizer} not found. Run scripts/train_tokenizer_v5.py first.")

    tokenizer = BPETokenizer()
    tokenizer.load(args.tokenizer)
    tokenizer_sha = file_sha256(args.tokenizer)
    eos_id = tokenizer.eos_token_id
    print(f"Loaded tokenizer: backend={tokenizer.backend}, vocab={tokenizer.vocab_size:,}, eos_id={eos_id}")

    if tokenizer.vocab_size != V5_CONFIG.vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size ({tokenizer.vocab_size}) != V5_CONFIG.vocab_size ({V5_CONFIG.vocab_size})."
        )

    train_shards, val_path, val_bytes_per_tok, _ = discover_dataset(args.data_dir, tokenizer_sha)
    train_loader = ShardedTokenLoader(
        train_shards, seq_len=args.seq_len, batch_size=args.micro_batch_size, seed=args.seed, shuffle=True
    )

    tokens_per_step = args.micro_batch_size * args.seq_len * args.grad_accum
    planned_tokens = args.max_steps * tokens_per_step
    planned_epochs = planned_tokens / max(train_loader.total_tokens, 1)

    print(
        f"Dataset: {len(train_shards)} train shard(s), {train_loader.total_tokens:,} unique train tokens | "
        f"val={'yes' if val_path else 'NONE'}"
    )
    print(
        f"Schedule: seq_len={args.seq_len}, micro_batch={args.micro_batch_size}, grad_accum={args.grad_accum} "
        f"({tokens_per_step:,} tok/step), max_steps={args.max_steps:,} -> {planned_tokens / 1e9:.2f}B tokens "
        f"({planned_epochs:.2f} epochs)"
    )
    if planned_epochs > 3.0:
        print(
            f"WARNING: Planned run is {planned_epochs:.1f} epochs over {train_loader.total_tokens:,} tokens. "
            f"Expect overfitting unless you prepare more shards or lower --max-steps."
        )

    model = EmsyAIModel(**V5_CONFIG.__dict__).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Initialized EmsyAI-v5 ({n_params / 1e6:.1f}M params | dim={V5_CONFIG.dim}, "
        f"layers={V5_CONFIG.n_layers}, vocab={V5_CONFIG.vocab_size}, dropout={V5_CONFIG.dropout}, "
        f"qk_norm={V5_CONFIG.qk_norm}, rope_theta={V5_CONFIG.rope_theta:g})"
    )

    # Weight decay only on >=2D tensors (Linear & Embedding weights), not RMSNorm scales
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
            f
            for f in os.listdir(args.checkpoint_dir)
            if f.endswith(".pt") and f != "best_model.pt"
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
                    f"does not match current tokenizer {tokenizer_sha[:12]}. "
                    f"Move or remove incompatible checkpoints before starting fresh."
                )

            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scaler_state_dict" in ckpt:
                scaler.load_state_dict(ckpt["scaler_state_dict"])

            start_step = int(ckpt.get("step", 0))
            tokens_seen = int(ckpt.get("tokens_seen", 0))
            best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            if "loader_state" in ckpt:
                train_loader.load_state_dict(ckpt["loader_state"])
            del ckpt
            if device == "cuda":
                torch.cuda.empty_cache()
            print(f"Resumed at step {start_step:,} ({tokens_seen:,} tokens seen, epoch {train_loader.epoch}).")
        else:
            print("No checkpoints found in checkpoint dir. Starting from scratch.")

    doc_aware = args.pack_mode == "doc_aware"
    causal_cache = (
        torch.tril(torch.ones((args.seq_len, args.seq_len), dtype=torch.bool, device=device)).unsqueeze(0)
        if doc_aware
        else None
    )
    metrics_path = os.path.join(args.checkpoint_dir, "metrics_v5.jsonl")

    print(f"\nStarting V5 training from step {start_step} to {args.max_steps} (pack_mode={args.pack_mode})...")
    model.train()
    optimizer.zero_grad(set_to_none=True)

    t0 = time.perf_counter()
    tokens_since_log = 0
    lossf = 0.0
    lr = get_lr(start_step, args.max_steps, args.warmup_steps, args.max_lr, args.min_lr)
    step = start_step

    try:
        for step in range(start_step, args.max_steps):
            lr = get_lr(step, args.max_steps, args.warmup_steps, args.max_lr, args.min_lr)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            lossf = 0.0
            for _ in range(args.grad_accum):
                x, y = train_loader.next_batch()
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

                attention_mask, position_ids, targets = build_document_packing_tensors(
                    x,
                    y,
                    eos_id=eos_id,
                    dtype=dtype,
                    doc_aware=doc_aware,
                    causal_mask=causal_cache,
                )

                use_amp = device == "cuda"
                with torch.amp.autocast(device_type="cuda" if use_amp else "cpu", dtype=dtype, enabled=use_amp):
                    logits, _ = model(x, attention_mask=attention_mask, position_ids=position_ids)
                    loss = F.cross_entropy(
                        logits.view(-1, logits.size(-1)),
                        targets.view(-1),
                        ignore_index=-100,
                    )
                    scaled_loss = loss / args.grad_accum

                scaler.scale(scaled_loss).backward()
                lossf += float(scaled_loss.item())
                step_toks = x.numel()
                tokens_seen += step_toks
                tokens_since_log += step_toks

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            next_step = step + 1

            if next_step % args.log_interval == 0 or step == start_step:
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

            if val_path is not None and (next_step % args.eval_interval == 0 or next_step == args.max_steps):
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
                        eos_id,
                        args.seq_len,
                        train_loader.state_dict(),
                    )
                    print(f"  Saved new best checkpoint to {best_path} (val_loss={val_loss:.4f})")

                # Reset log timer so eval time does not distort training Tok/sec
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

            if args.sample_interval > 0 and next_step % args.sample_interval == 0:
                generate_sample(model, tokenizer, device, prompt="def is_palindrome(s: str) -> bool:\n")
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

            if next_step % args.checkpoint_interval == 0 or next_step == args.max_steps:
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
            eos_id,
            args.seq_len,
            train_loader.state_dict(),
        )
        print(f"Emergency checkpoint saved to {ckpt_path}. Safe to close.")


if __name__ == "__main__":
    main()

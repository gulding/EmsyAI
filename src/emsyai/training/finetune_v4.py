import argparse
import math
import os

import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm

from emsyai.config import MODEL_CONFIGS
from emsyai.model.packing import chunked_lm_head_cross_entropy_backward
from emsyai.model.transformer import EmsyAIModel
from emsyai.tokenizer import BPETokenizer
from emsyai.training.finetune import get_instruct_dataloader

VERSION_CONFIGS = MODEL_CONFIGS


def get_lr(step: int, max_steps: int, warmup_steps: int, max_lr: float, min_lr: float = 1e-6) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(warmup_steps, 1)
    if step >= max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def finetune():
    parser = argparse.ArgumentParser(description="Full-parameter SFT for EmsyAI V2-V5")
    parser.add_argument("--steps", type=int, default=5000, help="Total SFT steps")
    parser.add_argument("--batch_size", type=int, default=2, help="Micro-batch size per forward pass")
    parser.add_argument("--grad_accum", type=int, default=16, help="Gradient accumulation steps")
    parser.add_argument("--seq_len", type=int, default=2048, help="Max sequence length")
    parser.add_argument("--lr", type=float, default=2e-5, help="Peak learning rate for full SFT")
    parser.add_argument("--version", type=str, default="v5", choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to base model checkpoint")
    parser.add_argument("--tokenizer", type=str, default="dataset/tokenizer_v5.json")
    parser.add_argument("--data", type=str, default="dataset/instruct.jsonl")
    parser.add_argument("--chunked-ce", type=int, default=1024, help="Chunked LM-head CE size (0 disables)")
    parser.add_argument("--grad-checkpoint", action="store_true", help="Enable gradient checkpointing for VRAM savings")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and torch.cuda.get_device_capability()[0] >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(f"Starting FULL PARAMETER Fine-Tuning ({args.version.upper()}) on {device}...")

    tokenizer = BPETokenizer()
    tokenizer.load(args.tokenizer)

    print(f"Loading Base Model from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint

    cfg = VERSION_CONFIGS[args.version]
    model = EmsyAIModel(**cfg.__dict__)
    model.load_state_dict(state)
    del checkpoint, state

    if args.grad_checkpoint:
        model.set_gradient_checkpointing(True)

    model.to(device)
    model.train()

    weight_decay = 0.05
    param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
    decay_params = [p for p in param_dict.values() if p.dim() >= 2]
    nodecay_params = [p for p in param_dict.values() if p.dim() < 2]
    optimizer = AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=(device == "cuda"),
    )

    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16 and device == "cuda"))

    print(f"Initializing Dataloader (Batch Size: {args.batch_size}, Max Seq Len: {args.seq_len}, Dynamic Padding: True)")
    dataloader = get_instruct_dataloader(
        tokenizer, batch_size=args.batch_size, seq_len=args.seq_len, data_path=args.data, dynamic_pad=True
    )
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    pbar = tqdm(range(1, args.steps + 1))
    moving_loss = 0.0
    warmup_steps = min(500, max(1, args.steps // 10))
    use_amp = device == "cuda"

    out_dir = f"checkpoints_{args.version}/instruct"
    os.makedirs(out_dir, exist_ok=True)
    optimizer.zero_grad(set_to_none=True)

    for step in pbar:
        current_lr = get_lr(step, args.steps, warmup_steps, args.lr)
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        loss_acc = torch.zeros((), device=device, dtype=torch.float32)

        for _ in range(args.grad_accum):
            x, y = next(dataloader)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda" if use_amp else "cpu", dtype=dtype, enabled=use_amp):
                if args.chunked_ce > 0:
                    h, _ = model.forward_hidden(x)
                    scaled_loss = chunked_lm_head_cross_entropy_backward(
                        h,
                        model.output,
                        y,
                        chunk_size=args.chunked_ce,
                        loss_scale_div=args.grad_accum,
                        scaler=scaler,
                    )
                else:
                    logits, _ = model(x)
                    loss = loss_fn(logits.view(-1, logits.size(-1)), y.view(-1))
                    scaled_loss = loss / args.grad_accum
                    scaler.scale(scaled_loss).backward()

            loss_acc += scaled_loss.detach().float()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        step_loss = float(loss_acc.item())
        moving_loss = 0.9 * moving_loss + 0.1 * step_loss if moving_loss > 0 else step_loss
        pbar.set_description(f"Loss: {moving_loss:.4f} | LR: {current_lr:.2e}")

        if step % 1000 == 0 or step == args.steps:
            path = os.path.join(out_dir, f"instruct_model_step_{step}.pt")
            torch.save(
                {
                    "step": step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": moving_loss,
                },
                path,
            )
            print(f"\nSaved Full-Parameter SFT checkpoint to {path}")

    print("\nFull Parameter Fine-Tuning complete!")


if __name__ == "__main__":
    finetune()

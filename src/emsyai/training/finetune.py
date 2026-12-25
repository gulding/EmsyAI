import argparse
import json
import os
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm

from emsyai.chat import load_model
from emsyai.model.lora import apply_lora
from emsyai.tokenizer import BPETokenizer


def get_instruct_dataloader(
    tokenizer: BPETokenizer,
    batch_size: int = 4,
    seq_len: int = 512,
    data_path: str = "dataset/instruct.jsonl",
    dynamic_pad: bool = True,
):
    """
    Loads `instruct.jsonl`, batch-encodes with `tokenizer.encode_batch`, masks prompt tokens
    to `-100`, and pads each batch dynamically to the longest sequence in the batch (aligned
    to 64 for Tensor Core efficiency) instead of always padding to `seq_len`.
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Instruction dataset not found at {data_path}.")

    with open(data_path, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f if line.strip()]

    prompts = [f"[USER]\n{item['instruction']}\n[MODEL]\n" for item in data]
    outputs = [f"{item['output']}<|eos|>" for item in data]

    prompt_toks_all = tokenizer.encode_batch(prompts, allowed_special=set())
    output_toks_all = tokenizer.encode_batch(outputs, allowed_special={"<|eos|>"})

    tokenized_examples: List[Tuple[List[int], List[int]]] = []
    for p_toks, o_toks in zip(prompt_toks_all, output_toks_all):
        tokens = (p_toks + o_toks)[: seq_len + 1]
        labels = ([-100] * len(p_toks) + o_toks)[: seq_len + 1]
        if len(tokens) >= 2:
            tokenized_examples.append((tokens, labels))

    pad_id = tokenizer.pad_token_id

    def batch_generator():
        n = len(tokenized_examples)
        while True:
            indices = torch.randint(0, n, (batch_size,)).tolist()
            batch = [tokenized_examples[idx] for idx in indices]

            if dynamic_pad:
                max_len = max(len(t) - 1 for t, _ in batch)
                # Round up to multiple of 64 (capped at seq_len) for Tensor Core utilization
                target_len = min(seq_len, max(64, ((max_len + 63) // 64) * 64))
            else:
                target_len = seq_len

            x_batch = torch.full((batch_size, target_len), pad_id, dtype=torch.long)
            y_batch = torch.full((batch_size, target_len), -100, dtype=torch.long)

            for i, (tokens, labels) in enumerate(batch):
                usable = min(len(tokens) - 1, target_len)
                x_batch[i, :usable] = torch.tensor(tokens[:usable], dtype=torch.long)
                y_batch[i, :usable] = torch.tensor(labels[1 : usable + 1], dtype=torch.long)

            yield x_batch, y_batch

    return batch_generator()


def finetune():
    parser = argparse.ArgumentParser(description="LoRA instruction fine-tuning for EmsyAI V2-V5")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--version", type=str, default="v5", choices=["v2", "v3", "v4", "v5", "v5_compact"])
    parser.add_argument("--checkpoint", type=str, default="checkpoints_v5/best_model.pt")
    parser.add_argument("--tokenizer", type=str, default="dataset/tokenizer_v5.json")
    parser.add_argument("--data", type=str, default="dataset/instruct.jsonl")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and torch.cuda.get_device_capability()[0] >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(f"Starting LoRA Fine-tuning ({args.version.upper()}) on {device}...")
    model, tokenizer = load_model(args.checkpoint, args.tokenizer, device, args.version)

    for param in model.parameters():
        param.requires_grad = False

    apply_lora(model, rank=args.rank, alpha=args.alpha)
    model.to(device)
    model.train()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.lr, weight_decay=0.01, fused=(device == "cuda"))

    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16 and device == "cuda"))

    print(f"Initializing Dataloader (Batch Size: {args.batch_size}, Max Seq Len: {args.seq_len}, Dynamic Padding: True)")
    dataloader = get_instruct_dataloader(
        tokenizer, batch_size=args.batch_size, seq_len=args.seq_len, data_path=args.data, dynamic_pad=True
    )
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    print(f"\nStarting Training for {args.steps} steps...")
    pbar = tqdm(range(1, args.steps + 1))
    moving_loss = 0.0
    use_amp = device == "cuda"

    for step in pbar:
        x, y = next(dataloader)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda" if use_amp else "cpu", dtype=dtype, enabled=use_amp):
            logits, _ = model(x)
            loss = loss_fn(logits.view(-1, logits.size(-1)), y.view(-1))

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        scaler.step(optimizer)
        scaler.update()

        loss_val = float(loss.item())
        moving_loss = 0.9 * moving_loss + 0.1 * loss_val if moving_loss > 0 else loss_val
        pbar.set_description(f"Loss: {moving_loss:.4f} | T={x.shape[1]}")

        if step % 1000 == 0 or step == args.steps:
            out_dir = f"checkpoints_{args.version}/lora"
            os.makedirs(out_dir, exist_ok=True)
            path = os.path.join(out_dir, f"instruct_lora_step_{step}.pt")
            lora_state_dict = {k: v for k, v in model.state_dict().items() if "lora_" in k}
            torch.save(lora_state_dict, path)
            print(f"\nSaved checkpoint to {path}")

    print("\nLoRA fine-tuning complete!")


if __name__ == "__main__":
    finetune()

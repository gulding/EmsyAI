import argparse
import json
import math
import os
import re
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm

from emsyai.config import ModelConfig, V2_CONFIG, V3_CONFIG, V4_CONFIG, V5_CONFIG
from emsyai.model.transformer import EmsyAIModel
from emsyai.tokenizer import BPETokenizer
from emsyai.training.evaluate import evaluate_loss_and_perplexity
from emsyai.training.train_v5 import fixed_val_batches

VERSION_CONFIGS: Dict[str, ModelConfig] = {
    "v2": V2_CONFIG,
    "v3": V3_CONFIG,
    "v4": V4_CONFIG,
    "v5": V5_CONFIG,
}


def load_eval_model(
    checkpoint_path: str,
    tokenizer_path: str,
    version: str,
    device: str,
    lora_path: Optional[str] = None,
) -> Tuple[EmsyAIModel, BPETokenizer, ModelConfig]:
    cfg = VERSION_CONFIGS[version]
    tokenizer = BPETokenizer()
    tokenizer.load(tokenizer_path)

    model = EmsyAIModel(**cfg.__dict__)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)

    if lora_path:
        from emsyai.model.lora import apply_lora

        apply_lora(model, rank=8, alpha=16.0)
        lora_state = torch.load(lora_path, map_location="cpu", weights_only=False)
        model.load_state_dict(lora_state, strict=False)

    model.to(device)
    model.eval()
    return model, tokenizer, cfg


@torch.no_grad()
def score_continuation(
    model: EmsyAIModel,
    tokenizer: BPETokenizer,
    context: str,
    continuation: str,
    device: str,
    dtype: torch.dtype,
) -> Tuple[float, int, bool]:
    """
    Computes exact `log P(continuation | context)` using lm-eval-harness boundary handling.
    Returns `(sum_logprob, n_target_tokens, greedy_exact_match)`.
    """
    ctx_ids = tokenizer.encode(context)
    full_ids = tokenizer.encode(context + continuation)

    # Locate boundary where continuation diverges from context (handles rare cross-boundary BPE merges)
    prefix_len = 0
    limit = min(len(ctx_ids), len(full_ids))
    while prefix_len < limit and ctx_ids[prefix_len] == full_ids[prefix_len]:
        prefix_len += 1

    if prefix_len == 0:
        prefix_len = 1
    if len(full_ids) <= prefix_len:
        # Fallback: encode separately if merge collapsed continuation completely
        cont_ids = tokenizer.encode(continuation)
        if not cont_ids:
            return 0.0, 0, False
        full_ids = ctx_ids + cont_ids
        prefix_len = len(ctx_ids)

    max_len = model.max_seq_len
    if len(full_ids) > max_len + 1:
        trim = len(full_ids) - (max_len + 1)
        full_ids = full_ids[trim:]
        prefix_len = max(1, prefix_len - trim)

    inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor(full_ids[prefix_len:], dtype=torch.long, device=device)

    use_amp = "cuda" in device and dtype in (torch.bfloat16, torch.float16)
    with torch.amp.autocast(device_type="cuda" if "cuda" in device else "cpu", dtype=dtype, enabled=use_amp):
        logits, _ = model(inp)

    # Logit at position i predicts token i+1; continuation starts at full_ids[prefix_len]
    cont_logits = logits[0, prefix_len - 1 : len(full_ids) - 1, :].float()
    log_probs = F.log_softmax(cont_logits, dim=-1)
    token_log_probs = log_probs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)

    greedy_match = bool(torch.equal(cont_logits.argmax(dim=-1), tgt))
    return float(token_log_probs.sum().item()), int(tgt.numel()), greedy_match


def _preprocess_hellaswag(text: str) -> str:
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text.strip()


def eval_hellaswag(model, tokenizer, device, dtype, limit: Optional[int] = None) -> Dict:
    ds = load_dataset("Rowan/hellaswag", split="validation", token=False)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))

    correct = 0
    correct_norm = 0
    total = 0

    for row in tqdm(ds, desc="HellaSwag", leave=False):
        label = int(row["label"])
        ctx = _preprocess_hellaswag(row["activity_label"] + ": " + row["ctx_a"] + " " + row["ctx_b"].capitalize())
        endings = [_preprocess_hellaswag(e) for e in row["endings"]]

        raw_scores = []
        norm_scores = []
        for end in endings:
            cont = " " + end
            lp, _, _ = score_continuation(model, tokenizer, ctx, cont, device, dtype)
            raw_scores.append(lp)
            norm_scores.append(lp / max(len(cont.encode("utf-8")), 1))

        if int(np.argmax(raw_scores)) == label:
            correct += 1
        if int(np.argmax(norm_scores)) == label:
            correct_norm += 1
        total += 1

    return {
        "n": total,
        "acc": correct / max(total, 1),
        "acc_norm": correct_norm / max(total, 1),
        "random_baseline": 0.25,
    }


def eval_arc_easy(model, tokenizer, device, dtype, limit: Optional[int] = None) -> Dict:
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test", token=False)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))

    correct = 0
    correct_norm = 0
    total = 0

    for row in tqdm(ds, desc="ARC-Easy", leave=False):
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        if row["answerKey"] not in labels:
            continue
        gold = labels.index(row["answerKey"])
        ctx = f"Question: {row['question']}\nAnswer:"

        raw_scores = []
        norm_scores = []
        for choice in texts:
            cont = " " + choice
            lp, _, _ = score_continuation(model, tokenizer, ctx, cont, device, dtype)
            raw_scores.append(lp)
            norm_scores.append(lp / max(len(cont.encode("utf-8")), 1))

        if int(np.argmax(raw_scores)) == gold:
            correct += 1
        if int(np.argmax(norm_scores)) == gold:
            correct_norm += 1
        total += 1

    return {
        "n": total,
        "acc": correct / max(total, 1),
        "acc_norm": correct_norm / max(total, 1),
        "random_baseline": 0.25,
    }


def eval_piqa(model, tokenizer, device, dtype, limit: Optional[int] = None) -> Dict:
    ds = load_dataset("baber/piqa", split="validation", token=False)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))

    correct = 0
    correct_norm = 0
    total = 0

    for row in tqdm(ds, desc="PIQA", leave=False):
        gold = int(row["label"])
        ctx = f"Question: {row['goal']}\nAnswer:"
        choices = [" " + row["sol1"], " " + row["sol2"]]

        raw_scores = []
        norm_scores = []
        for cont in choices:
            lp, _, _ = score_continuation(model, tokenizer, ctx, cont, device, dtype)
            raw_scores.append(lp)
            norm_scores.append(lp / max(len(cont.encode("utf-8")), 1))

        if int(np.argmax(raw_scores)) == gold:
            correct += 1
        if int(np.argmax(norm_scores)) == gold:
            correct_norm += 1
        total += 1

    return {
        "n": total,
        "acc": correct / max(total, 1),
        "acc_norm": correct_norm / max(total, 1),
        "random_baseline": 0.50,
    }


def eval_lambada(model, tokenizer, device, dtype, limit: Optional[int] = None) -> Dict:
    ds = load_dataset("EleutherAI/lambada_openai", "en", split="test", token=False)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))

    total_nll = 0.0
    total_target_bytes = 0
    exact_matches = 0
    total = 0

    for row in tqdm(ds, desc="LAMBADA", leave=False):
        text = row["text"].strip()
        parts = text.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        ctx, target_word = parts
        cont = " " + target_word
        lp, n_toks, match = score_continuation(model, tokenizer, ctx, cont, device, dtype)
        if n_toks == 0:
            continue
        total_nll += -lp
        total_target_bytes += len(cont.encode("utf-8"))
        if match:
            exact_matches += 1
        total += 1

    avg_word_nll = total_nll / max(total, 1)
    return {
        "n": total,
        "acc": exact_matches / max(total, 1),
        "word_ppl": math.exp(min(avg_word_nll, 50.0)),
        "target_bpb": (total_nll / math.log(2.0)) / max(total_target_bytes, 1),
    }


def eval_heldout_val(
    model,
    tokenizer,
    val_bin: str,
    seq_len: int,
    batch_size: int,
    max_batches: int,
    doc_aware: bool,
    device: str,
    dtype: torch.dtype,
) -> Dict:
    val_iter = fixed_val_batches(val_bin, seq_len=seq_len, batch_size=batch_size, max_batches=max_batches)
    val_loss, val_ppl, n_toks = evaluate_loss_and_perplexity(
        model,
        val_iter,
        device=device,
        max_batches=max_batches,
        eos_id=tokenizer.eos_token_id,
        doc_aware=doc_aware,
        dtype=dtype,
    )

    val_bpb = None
    manifest_path = os.path.join(os.path.dirname(val_bin), "manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        vinfo = manifest.get("val")
        if vinfo and vinfo.get("utf8_bytes") and vinfo.get("tokens"):
            bytes_per_tok = vinfo["utf8_bytes"] / vinfo["tokens"]
            val_bpb = (val_loss / math.log(2.0)) / bytes_per_tok

    return {
        "val_loss": val_loss,
        "val_ppl": val_ppl,
        "val_bpb": val_bpb,
        "tokens_evaluated": n_toks,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Smooth evaluation suite for EmsyAI (Val PPL/BPB + HellaSwag + ARC-Easy + PIQA + LAMBADA)"
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint path (.pt)")
    parser.add_argument("--lora", type=str, default=None, help="Optional LoRA checkpoint")
    parser.add_argument("--tokenizer", type=str, default=os.path.join("dataset", "tokenizer_v5.json"))
    parser.add_argument("--version", type=str, default="v5", choices=["v2", "v3", "v4", "v5"])
    parser.add_argument("--val-bin", type=str, default=os.path.join("dataset", "v5_shards", "val.bin"))
    parser.add_argument("--tasks", type=str, default="val,hellaswag,arc_easy,piqa,lambada")
    parser.add_argument("--limit", type=int, default=500, help="Max examples per zero-shot task (0 = full split)")
    parser.add_argument("--val-seq-len", type=int, default=2048)
    parser.add_argument("--val-batches", type=int, default=60)
    parser.add_argument("--out-json", type=str, default=None, help="Optional path to save JSON report")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    limit = args.limit if args.limit and args.limit > 0 else None

    print(f"Loading {args.version.upper()} from {args.checkpoint} on {device} ({dtype})...")
    model, tokenizer, cfg = load_eval_model(args.checkpoint, args.tokenizer, args.version, device, args.lora)

    tasks = [t.strip().lower() for t in args.tasks.split(",") if t.strip()]
    results: Dict[str, Dict] = {
        "checkpoint": args.checkpoint,
        "version": args.version,
        "tokenizer": args.tokenizer,
        "limit": limit,
        "metrics": {},
    }

    t0 = time.perf_counter()
    for task in tasks:
        if task == "val":
            if not os.path.exists(args.val_bin):
                print(f"Skipping 'val': {args.val_bin} not found.")
                continue
            res = eval_heldout_val(
                model,
                tokenizer,
                args.val_bin,
                seq_len=min(args.val_seq_len, cfg.max_seq_len),
                batch_size=2,
                max_batches=args.val_batches,
                doc_aware=(args.version == "v5"),
                device=device,
                dtype=dtype,
            )
        elif task == "hellaswag":
            res = eval_hellaswag(model, tokenizer, device, dtype, limit=limit)
        elif task == "arc_easy":
            res = eval_arc_easy(model, tokenizer, device, dtype, limit=limit)
        elif task == "piqa":
            res = eval_piqa(model, tokenizer, device, dtype, limit=limit)
        elif task == "lambada":
            res = eval_lambada(model, tokenizer, device, dtype, limit=limit)
        else:
            print(f"Unknown task {task!r}, skipping.")
            continue

        results["metrics"][task] = res

    elapsed = time.perf_counter() - t0
    results["elapsed_sec"] = round(elapsed, 1)

    print("\n" + "=" * 68)
    print(f"EmsyAI Evaluation Report ({args.version.upper()} | {os.path.basename(args.checkpoint)})")
    print("=" * 68)
    for task, m in results["metrics"].items():
        if task == "val":
            bpb = f", BPB={m['val_bpb']:.4f}" if m.get("val_bpb") is not None else ""
            print(f"  Val Held-Out : loss={m['val_loss']:.4f}, PPL={m['val_ppl']:.2f}{bpb} ({m['tokens_evaluated']:,} tok)")
        elif task == "lambada":
            print(
                f"  LAMBADA ({m['n']:4d}): acc={m['acc']*100:5.2f}%, "
                f"word_ppl={m['word_ppl']:.2f}, target_BPB={m['target_bpb']:.4f}"
            )
        else:
            print(
                f"  {task.upper():10s} ({m['n']:4d}): acc={m['acc']*100:5.2f}%, "
                f"acc_norm={m['acc_norm']*100:5.2f}% (random={m['random_baseline']*100:.0f}%)"
            )
    print(f"Elapsed: {elapsed:.1f}s")
    print("=" * 68)

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Saved report to {args.out_json}")


if __name__ == "__main__":
    main()

import argparse
import json
import torch
from datasets import load_dataset
from tqdm import tqdm

from emsyai.chat import load_model
from emsyai.model.generate import generate
from emsyai.model.lora import apply_lora, merge_lora


def main():
    parser = argparse.ArgumentParser(description="Generate HumanEval completions using KV-cached BF16 inference")
    parser.add_argument("--checkpoint", type=str, default="checkpoints_v5/best_model.pt")
    parser.add_argument("--lora", type=str, default=None, help="Optional LoRA checkpoint to merge")
    parser.add_argument("--tokenizer", type=str, default="dataset/tokenizer_v5.json")
    parser.add_argument("--version", type=str, default="v5", choices=["v2", "v3", "v4", "v5", "v5_compact"])
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temp", type=float, default=0.2)
    parser.add_argument("--out", type=str, default="humaneval_samples.jsonl")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {args.version.upper()} on {device}...")

    model, tokenizer = load_model(args.checkpoint, args.tokenizer, device, args.version)

    if args.lora:
        print(f"Applying and merging LoRA adapters from {args.lora}...")
        apply_lora(model, rank=8, alpha=16.0)
        lora_ckpt = torch.load(args.lora, map_location="cpu", weights_only=True)
        model.load_state_dict(lora_ckpt, strict=False)
        model.to(device)
        merge_lora(model)

    model.eval()

    print("Fetching HumanEval dataset...")
    humaneval = load_dataset("openai/openai_humaneval", split="test", token=False)

    print(f"Generating completions for {len(humaneval)} tasks (KV-cached BF16)...")
    with open(args.out, "w", encoding="utf-8") as f:
        for task in tqdm(humaneval):
            prompt = task["prompt"]
            task_id = task["task_id"]

            instruct_prompt = (
                f"[USER]\nComplete the following Python code. Output ONLY the valid Python code "
                f"for the function, nothing else.\n\n```python\n{prompt}```\n[MODEL]\n```python\n{prompt}"
            )

            full_output = generate(
                model=model,
                tokenizer=tokenizer,
                prompt=instruct_prompt,
                max_new_tokens=args.max_tokens,
                temperature=args.temp,
                top_k=40,
                top_p=0.95,
                repetition_penalty=1.0,
                device=device,
            )
            completion = full_output[len(instruct_prompt) :]
            if "```" in completion:
                completion = completion.split("```")[0]

            f.write(json.dumps({"task_id": task_id, "completion": completion}) + "\n")
            f.flush()

    print(f"\nDone! Saved to {args.out}.")
    print(f"Run grading with: uv run evaluate_functional_correctness {args.out}")


if __name__ == "__main__":
    main()

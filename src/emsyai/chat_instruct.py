import argparse
import torch
import os
from emsyai.model.transformer import EmsyAIModel
from emsyai.tokenizer import BPETokenizer
from emsyai.model.generate import generate
from emsyai.chat import load_model
from emsyai.model.lora import apply_lora, merge_lora

def main():
    parser = argparse.ArgumentParser(description="EmsyAI Instruct Chat (LoRA)")
    parser.add_argument("--base_checkpoint", type=str, default="checkpoints_v3/model_step_5000.pt")
    parser.add_argument("--lora_checkpoint", type=str, default="checkpoints_v3/lora/instruct_lora_step_10000.pt")
    parser.add_argument("--tokenizer", type=str, default="dataset/tokenizer_v2.json")
    parser.add_argument("--version", type=str, default="v5", choices=["v2", "v3", "v4", "v5", "v5_compact"], help="Model version architecture")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--rep_penalty", type=float, default=1.2)
    parser.add_argument("--max_tokens", type=int, default=150)
    
    args = parser.parse_args()
    chat_repl(
        args.base_checkpoint, args.lora_checkpoint, args.tokenizer, 
        args.version, args.temperature, args.top_k, args.top_p, 
        args.rep_penalty, args.max_tokens
    )

def chat_repl(base_checkpoint: str, lora_checkpoint: str, tokenizer_path: str, version: str = "v3", temperature: float = 0.2, top_k: int = 40, top_p: float = 0.9, rep_penalty: float = 1.2, max_tokens: int = 150):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. Load Base Model
    print(f"Loading Base Model ({version.upper()})...")
    model, tokenizer = load_model(base_checkpoint, tokenizer_path, device, version)
    
    # 2. Inject LoRA Layers
    print("Injecting LoRA architecture...")
    apply_lora(model, rank=8, alpha=16.0)
    
    # 3. Load and merge LoRA Weights for zero-overhead inference
    if lora_checkpoint is not None and os.path.exists(lora_checkpoint):
        print(f"Loading LoRA weights from {lora_checkpoint}...")
        lora_state = torch.load(lora_checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(lora_state, strict=False)
        model.to(device)
        merge_lora(model)
    else:
        print("No valid LoRA checkpoint provided, proceeding with base model only.")
        model.to(device)

    model.eval()
    
    print("\n" + "="*50)
    print(f"EmsyAI Instruct Chat (Device: {device})")
    print(f"Settings: Temp={temperature} (lowered for instruction following)")
    print("Type 'quit' or 'exit' to stop.")
    print("="*50 + "\n")
    
    while True:
        try:
            prompt = input("\n[USER]\n>>> ")
            if prompt.strip().lower() in ['quit', 'exit']:
                break
                
            if not prompt.strip():
                continue
                
            # Format the prompt using our exact training format
            formatted_prompt = f"[USER]\n{prompt}\n[MODEL]\n"
                
            print("\nGenerating...")
            output = generate(
                model=model,
                tokenizer=tokenizer,
                prompt=formatted_prompt,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=rep_penalty,
                device=device
            )
            
            print("-" * 50)
            # The generate function returns the prompt + output. We can slice it for cleaner reading.
            print(output)
            print("-" * 50 + "\n")
            
        except KeyboardInterrupt:
            print("\nInterrupted by user. Type 'quit' to exit.")
        except EOFError:
            break

if __name__ == "__main__":
    main()

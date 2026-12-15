import gradio as gr
from llama_cpp import Llama
from huggingface_hub import hf_hub_download

# 1. Download the GGUF model directly from your Hugging Face model repo
print("Downloading EmsyAI V4 weights...")
model_path = hf_hub_download(
    repo_id="gulding/EmsyAI", 
    filename="emsyai-v4-instruct-f32.gguf"
)

# 2. Load the model using llama.cpp 
# (This runs perfectly on HF Spaces Linux containers without you needing to compile C++)
print("Loading model into memory...")
llm = Llama(
    model_path=model_path,
    n_ctx=4096,
    n_threads=4, # Use 4 CPU threads (standard for free HF spaces)
)

# 3. Define the chat generation function
def generate(message, history):
    # Format prompt using EmsyAI's [USER] / [MODEL] format
    prompt = ""
    for user_msg, model_msg in history:
        prompt += f"[USER]\n{user_msg}\n[MODEL]\n{model_msg}\n"
    
    prompt += f"[USER]\n{message}\n[MODEL]\n"
    
    # Stream the output token by token
    response = ""
    output = llm(
        prompt,
        max_tokens=256,
        stop=["[USER]", "<|eos|>"], # Stop if it tries to hallucinate a new user turn
        temperature=0.2,
        stream=True
    )
    
    for chunk in output:
        token = chunk["choices"][0]["text"]
        response += token
        yield response

# 4. Build the Gradio UI
demo = gr.ChatInterface(
    generate,
    title="EmsyAI (V4) - 196M Parameters",
    description="Chat with EmsyAI! This is a from-scratch 196M parameter language model built purely for educational purposes. It was trained on 2 Billion tokens and instruction-tuned on CodeAlpaca. It is small and will hallucinate, but it's an honest attempt at understanding Python!",
    examples=[
        "Write a python function to check if a number is even.",
        "def fibonacci(n):",
        "Write a Python script to print Hello World."
    ],
    theme=gr.themes.Soft(),
)

if __name__ == "__main__":
    demo.launch()

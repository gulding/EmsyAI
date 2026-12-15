from huggingface_hub import HfApi

def deploy_space():
    api = HfApi()
    # We create a new Space under your username
    space_id = "gulding/EmsyAI-Demo"
    
    print(f"Creating Hugging Face Space '{space_id}'...")
    try:
        api.create_repo(
            repo_id=space_id, 
            repo_type="space", 
            space_sdk="gradio", 
            exist_ok=True
        )
        print("Space created (or already existed)!")
    except Exception as e:
        print(f"Error creating space: {e}")
        return
        
    print("Uploading Gradio app files (app.py, requirements.txt)...")
    try:
        api.upload_folder(
            folder_path="demo",
            repo_id=space_id,
            repo_type="space",
            commit_message="Deploy Gradio app"
        )
        print(f"\nSUCCESS! 🚀")
        print(f"Your live demo is building right now.")
        print(f"Check it out at: https://huggingface.co/spaces/{space_id}")
    except Exception as e:
        print(f"Failed to upload files: {e}")

if __name__ == "__main__":
    deploy_space()

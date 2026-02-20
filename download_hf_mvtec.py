
import os
from huggingface_hub import snapshot_download
import shutil

def download_mvtec_hazelnut():
    print("Attempting to download MVTec AD (Hazelnut) from Hugging Face mirror...")
    try:
        # Download hazelnut category from cappelchi/mvtec_ad
        # This is a common mirror. We download only the hazelnut folder if possible or the whole thing.
        # snapshot_download usually downloads the repo.
        # We can try to use allow_patterns to limit it.
        
        repo_id = "cappelchi/mvtec_ad"
        local_dir = "data/mvtec_hf_mirror"
        
        print(f"Downloading {repo_id} to {local_dir}...")
        snapshot_download(repo_id=repo_id, 
                          repo_type="dataset", 
                          local_dir=local_dir, 
                          allow_patterns="hazelnut/*",
                          resume_download=True)
                          
        print("Download complete.")
        
        # Move to expected structure
        # Expected: data/hazelnut/train, data/hazelnut/test, etc.
        # The mirror structure might vary. We inspect it.
        
        src_path = os.path.join(local_dir, "hazelnut")
        dest_path = "data/hazelnut"
        
        if os.path.exists(src_path):
            if os.path.exists(dest_path):
                print(f"Warning: {dest_path} already exists. Merging/Overwriting...")
                # shutil.rmtree(dest_path) 
            
            # Simple copy/move logic
            # Use cp -r command or python logic
            os.system(f"cp -r {src_path}/* data/hazelnut/")
            print(f"Copied hazelnut data to {dest_path}")
        else:
            print(f"Could not find 'hazelnut' folder in {local_dir}. Check download structure.")
            os.system(f"ls -R {local_dir}")
            
    except Exception as e:
        print(f"Download failed: {e}")

if __name__ == "__main__":
    download_mvtec_hazelnut()

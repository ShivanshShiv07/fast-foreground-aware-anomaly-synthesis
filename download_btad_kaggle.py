
import os
import json
import subprocess
import sys

def setup_kaggle_and_download():
    print("=== BTAD Dataset Downloader (Kaggle) ===")
    print("This script will configure your Kaggle credentials and download the dataset.")
    print("You can find your credentials at https://www.kaggle.com/settings -> API -> Create New Token")
    print("==========================================")
    
    username = input("Enter your Kaggle Username: ").strip()
    if not username:
        print("Username cannot be empty.")
        return
        
    key = input("Enter your Kaggle Key (not password): ").strip()
    if not key:
        print("Key cannot be empty.")
        return
    
    # Setup ~/.kaggle/kaggle.json
    kaggle_dir = os.path.expanduser("~/.kaggle")
    os.makedirs(kaggle_dir, exist_ok=True)
    config_path = os.path.join(kaggle_dir, "kaggle.json")
    
    config = {"username": username, "key": key}
    with open(config_path, "w") as f:
        json.dump(config, f)
        
    os.chmod(config_path, 0o600)
    print(f"Credentials saved to {config_path}")
    
    # Download
    dataset = "tuanatran/btad-beantech-anomaly-detection"
    target_dir = "data"
    
    print(f"\nDownloading {dataset} to {target_dir}...")
    print("This may take a few minutes...")
    
    try:
        # Use the vendored kaggle binary or system one
        cmd = ["kaggle", "datasets", "download", "-d", dataset, "-p", target_dir, "--unzip"]
        subprocess.run(cmd, check=True)
        print("\nDownload successful!")
        
        # Organize structure if needed
        # Expected structure: data/btad/01, data/btad/02 etc.
        # Check what we got
        print("Directory contents:")
        subprocess.run(["ls", "-F", target_dir])
        
    except subprocess.CalledProcessError as e:
        print(f"\nError: Download failed. Please check your credentials and internet connection.")
        print("Ensure 'kaggle' is in your PATH. You may need to run: pip install kaggle")
        sys.exit(1)
    except FileNotFoundError:
        print("\nError: 'kaggle' command not found. Please install it with: pip install kaggle")
        sys.exit(1)

if __name__ == "__main__":
    setup_kaggle_and_download()

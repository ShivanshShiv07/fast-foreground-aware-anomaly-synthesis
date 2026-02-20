from huggingface_hub import hf_hub_download
import tarfile
import os

def download_and_extract():
    repo_id = "ProgrammerGnome/MVTecAD"
    filename = "mvtec_anomaly_detection.tar.xz"
    local_dir = "data"
    
    print(f"Downloading {filename} from {repo_id}...")
    path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset", local_dir=local_dir)
    print(f"Downloaded to {path}")
    
    print("Extracting...")
    # Tarfile might not support xz in older python, but 3.13 should be fine.
    # Alternatively use command line tar.
    
    # Using system tar for reliability with .xz
    ret = os.system(f"tar -xf {path} -C {local_dir}")
    if ret == 0:
        print("Extraction successful.")
    else:
        print("Extraction failed.")

if __name__ == "__main__":
    download_and_extract()

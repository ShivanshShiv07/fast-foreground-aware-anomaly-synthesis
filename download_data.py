from datasets import load_dataset
import os
from PIL import Image
import shutil

def download_and_organize_mvtec(category='hazelnut', root_dir='data_real'):
    print(f"Downloading MVTec-AD: {category}...")
    
    # Load from HuggingFace (mvtec-ad is gated/public usually)
    # Note: If this fails due to gating, we will need user token. 
    # But often 'mvtec/mvtec_ad' or similar mirrors differ.
    # Try public mirror
    try:
        ds = load_dataset("cappelchi/mvtec_ad", category, split="test", trust_remote_code=True)
    except Exception as e:
        print(f"Failed to load from Mirror: {e}")
        print("Attempting alternate source or manual instruction needed.")
        return

    print(f"Downloaded {len(ds)} test images.")
    
    # Organize
    # data_real/hazelnut/test/good
    # data_real/hazelnut/test/crack ...
    
    base_path = os.path.join(root_dir, category, 'test')
    os.makedirs(base_path, exist_ok=True)
    
    for item in ds:
        # structure: image, label, mask, etc.
        img = item['image']
        label = item['label'] # 0=good, 1=anomaly usually
        # But commonly defects have names in HF dataset features
        
        # We need to map label/folders.
        # Let's inspect one item structure in print if possible, but assuming standard.
        # usually text_label is present
        defect_type = "anomaly" # generic if unavailable
        if label == 0:
            defect_type = "good"
        
        save_dir = os.path.join(base_path, defect_type)
        os.makedirs(save_dir, exist_ok=True)
        
        # Save image
        idx = len(os.listdir(save_dir))
        img.save(os.path.join(save_dir, f"{idx:03d}.png"))
        
        # Save mask if available (item['mask'])
        if 'mask' in item and item['mask'] is not None:
             mask_dir = os.path.join(root_dir, category, 'ground_truth', defect_type)
             os.makedirs(mask_dir, exist_ok=True)
             item['mask'].save(os.path.join(mask_dir, f"{idx:03d}_mask.png"))

    print(f"Data organized in {root_dir}")

if __name__ == "__main__":
    download_and_organize_mvtec('hazelnut')

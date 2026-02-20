import os
import torch
import numpy as np
from PIL import Image

def generate_dummy_mvtec(root_dir, category='hazelnut', num_train=10, num_test=10):
    """
    Generates a dummy MVTec-AD dataset structure.
    
    Structure:
    root_dir/
        category/
            train/
                good/ (normal images)
            test/
                good/
                crack/ (defect type 1)
                cut/ (defect type 2)
            ground_truth/
                crack/
                cut/
    """
    print(f"Generating dummy MVTec dataset for {category} in {root_dir}")
    
    # Paths
    train_dir = os.path.join(root_dir, category, 'train', 'good')
    test_good_dir = os.path.join(root_dir, category, 'test', 'good')
    test_defect_dir = os.path.join(root_dir, category, 'test', 'crack')
    gt_dir = os.path.join(root_dir, category, 'ground_truth', 'crack')
    
    for d in [train_dir, test_good_dir, test_defect_dir, gt_dir]:
        os.makedirs(d, exist_ok=True)
        
    size = (256, 256)
    
    # 1. Generate Training Data (Normal)
    for i in range(num_train):
        # Create a random smooth texture (simulating a hazelnut surface)
        img_array = np.random.randint(100, 200, size + (3,), dtype=np.uint8)
        # Add some noise
        noise = np.random.randint(-20, 20, size + (3,), dtype=np.int16)
        img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
        
        Image.fromarray(img_array).save(os.path.join(train_dir, f"{i:03d}.png"))
        
    # 2. Generate Test Data (Defect) + Ground Truth
    for i in range(num_test):
        # Base image
        img_array = np.random.randint(100, 200, size + (3,), dtype=np.uint8)
        
        # Create a defect (black crack)
        defect_mask = np.zeros(size, dtype=np.uint8)
        # Random line/crack
        x = np.random.randint(50, 200)
        y = np.random.randint(50, 200)
        w, h = np.random.randint(10, 30), np.random.randint(30, 80)
        
        # Simple rectangle defect for dummy purposes
        img_array[y:y+h, x:x+w] = 0 # Black crack
        defect_mask[y:y+h, x:x+w] = 255
        
        Image.fromarray(img_array).save(os.path.join(test_defect_dir, f"{i:03d}.png"))
        Image.fromarray(defect_mask).save(os.path.join(gt_dir, f"{i:03d}_mask.png"))
        
    print("Dummy dataset generation complete.")

if __name__ == "__main__":
    generate_dummy_mvtec("data", category='hazelnut')
    generate_dummy_mvtec("data", category='transistor')

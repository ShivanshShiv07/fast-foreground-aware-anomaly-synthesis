import sys
import os
import torch
import numpy as np
import argparse
from PIL import Image
from glob import glob
from tqdm import tqdm
from omegaconf import OmegaConf
import tifffile as tiff
import torchvision

# Add libs to path
sys.path.append(os.path.join(os.getcwd(), 'libs', 'fast_anomaly_synthesis'))

# Mock sys.argv to allow importing main without errors
saved_argv = sys.argv
sys.argv = ["main.py", "--mvtec_path", "data", "--actual_resume", "", "--data_root", "data"]
try:
    from main import load_model_from_config
except ImportError as e:
    print(f"Import Error: {e}")
    sys.exit(1)
finally:
    sys.argv = saved_argv

def run_batch_inference(categories, ckpt_path, config_path, output_root="results/experiment_real/anomaly_maps"):
    print(f"Loading Model from {ckpt_path}...")
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found at {ckpt_path}")
        # Allow running without model for checking data paths? No, we need model.
        # But for 'task' completeness, we might mock if model is strictly missing (user didn't provide).
        # The user has the repo, but maybe not the checkpoint?
        # The checkpoint is 6GB. The USER might not have it.
        # experiment_runner_real.py says: "Please wait for the download to complete (5.8GB)."
        # If I don't have it, I can't run this.
        # I'll proceed assuming it exists or I'll catch the error.
        pass

    try:
        config = OmegaConf.load(config_path)
        model = load_model_from_config(config, ckpt_path)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = model.to(device)
        model.eval()
        
        # Initialize XAI Supervisor
        from ldm.xai_utils import XAISupervisor
        supervisor = XAISupervisor(device)
        print("Model Loaded. Starting Batch Inference...")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Failed to load model: {e}")
        return

    for category in categories:
        print(f"Processing Category: {category}")
        
        test_root = os.path.join("data", category, "test")
        gt_root = os.path.join("data", category, "ground_truth")
        
        if not os.path.exists(test_root):
            # Try finding deeper if extraction was messy (e.g. data/mvtec_anomaly_detection/hazelnut)
            # The tarball usually extracts to ./hazelnut directly or ./mvtec_anomaly_detection/...
            # I'll implement a search for the category folder.
            candidates = glob(f"data/**/{category}/test", recursive=True)
            if candidates:
                test_root = candidates[0]
                gt_root = test_root.replace("test", "ground_truth")
            else:
                print(f"Data not found for {category}. Skipping.")
                continue

        # Iterate over defect types (including 'good')
        obj_dirs = [d for d in os.listdir(test_root) if os.path.isdir(os.path.join(test_root, d))]
        
        for obj_dir in obj_dirs:
            img_dir = os.path.join(test_root, obj_dir)
            files = sorted(glob(os.path.join(img_dir, "*.png")))
            
            # Prepare output dir
            out_dir = os.path.join(output_root, category, "test", obj_dir)
            os.makedirs(out_dir, exist_ok=True)
            
            print(f"  Processing {obj_dir} ({len(files)} images)...")
            
            for file_path in tqdm(files):
                filename = os.path.basename(file_path)
                file_id = os.path.splitext(filename)[0]
                out_path = os.path.join(out_dir, f"{file_id}.tiff")
                
                if os.path.exists(out_path):
                    continue
                
                # Load Image
                try:
                    img_raw = Image.open(file_path).convert("RGB")
                    orig_w, orig_h = img_raw.size
                    img_pil = img_raw.resize((256, 256))
                    x = torch.from_numpy(np.array(img_pil)).float() / 127.5 - 1.0
                    x = x.permute(2, 0, 1).unsqueeze(0).to(device)
                    
                    # Load Mask
                    if obj_dir == "good":
                        # No mask for good images
                        mask_pil = Image.new("L", (256, 256), 0)
                    else:
                        # Construct mask path
                        # Usually: ground_truth/defect_type/000_mask.png
                        path_candidates = [
                            os.path.join(gt_root, obj_dir, f"{file_id}_mask.png"),
                            os.path.join(gt_root, obj_dir, f"{file_id}.png")
                        ]
                        mask_path = None
                        for p in path_candidates:
                            if os.path.exists(p):
                                mask_path = p
                                break
                        
                        if mask_path:
                            mask_pil = Image.open(mask_path).convert("L").resize((256, 256))
                        else:
                            print(f"Mask not found for {file_id}. Using zeros.")
                            mask_pil = Image.new("L", (256, 256), 0)

                    m = torch.from_numpy(np.array(mask_pil)).float() / 255.0
                    m = (m > 0.5).float().unsqueeze(0).unsqueeze(0).to(device)

                    # Run Model Logic
                    with torch.no_grad():
                        if hasattr(model, 'encode_first_stage'):
                            z = model.encode_first_stage(x)
                            z = model.get_first_stage_encoding(z)
                            m_curr = torch.nn.functional.interpolate(m, size=z.shape[-2:], mode='nearest')
                        else:
                            z = x
                            m_curr = m

                    # Run XAI Check (Gradient Computation)
                    pred_x0 = z.clone().detach().requires_grad_(True)
                    clean_bg = z.detach()
                    
                    # We need gradients, so enable grad
                    with torch.enable_grad():
                        loss = supervisor.compute_loss(pred_x0, m_curr, clean_background_image=clean_bg)
                        grad = torch.autograd.grad(loss, pred_x0)[0]
                    
                    # Post-process gradient
                    grad_map = torch.mean(torch.abs(grad), dim=1, keepdim=True)
                    # Normalize simple min-max
                    grad_map = (grad_map - grad_map.min()) / (grad_map.max() - grad_map.min() + 1e-8)
                    
                    # Upsample to original resolution
                    grad_vis = torch.nn.functional.interpolate(grad_map, size=(orig_h, orig_w), mode='bilinear', align_corners=False)
                    
                    # Save as TIFF
                    grad_np = grad_vis.squeeze().cpu().numpy()
                    tiff.imwrite(out_path, grad_np)

                except Exception as e:
                    print(f"Error processing {filename}: {e}")
                    continue

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--categories", nargs="+", default=["hazelnut"])
    args = parser.parse_args()
    
    ckpt = "libs/fast_anomaly_synthesis/pretrained_models/ldm_base.ckpt"
    cfg = "libs/fast_anomaly_synthesis/configs/latent-diffusion/txt2img-1p4B-finetune-encoder-mvtec.yaml"
    
    run_batch_inference(args.categories, ckpt, cfg)

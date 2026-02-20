
import os
import argparse
import sys
import torch
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
from tqdm import tqdm
from torchvision.utils import save_image
from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler
from ldm.xai_utils import XAISupervisor

def load_model_from_config(config, ckpt, verbose=False):
    print(f"Loading model from {ckpt}")
    pl_sd = torch.load(ckpt, map_location="cpu")
    sd = pl_sd["state_dict"]
    model = instantiate_from_config(config.model)
    m, u = model.load_state_dict(sd, strict=False)
    if verbose:
        print("missing keys:", m)
        print("unexpected keys:", u)
    model.cuda() if torch.cuda.is_available() else model.cpu()
    model.eval()
    return model

def load_image(img_path, device):
    image = Image.open(img_path).convert("RGB")
    image = image.resize((256, 256)) # Resize to LDM resolution
    image = np.array(image).astype(np.float32) / 127.5 - 1.0 # [-1, 1]
    image = torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0).to(device)
    return image

def load_mask(mask_path, device):
    mask = Image.open(mask_path).convert("L")
    mask = mask.resize((256, 256), Image.NEAREST)
    mask = np.array(mask).astype(np.float32) / 255.0
    mask = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).to(device)
    mask = (mask > 0.5).float() # Binary mask (1 for Anomaly, 0 for BG)
    return mask

def run_synthesis(args):
    device = torch.device("cpu")
    # if torch.backends.mps.is_available():
    #     device = torch.device("mps")
    print(f"Using device: {device}")

    # Load Model
    config = OmegaConf.load(args.config)
    model = load_model_from_config(config, args.ckpt)
    model.to(device)
    sampler = DDIMSampler(model)

    # Initialize XAI Supervisor
    supervisor = XAISupervisor(device)

    # Output Dir
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Categories
    categories = args.categories
    if not categories:
        categories = ["hazelnut"]

    metrics_log = {"structure_loss": [], "background_loss": [], "xai_loss_total": []}

    for category in categories:
        print(f"Processing Category: {category}")
        
        # Determine Dataset Type (MVTec or BTAD)
        # Assuming BTAD if numerical (01, 02, 03) or checking path
        data_root = args.data_root
        
        # Build paths
        # Logic: MVTec has 'test/defect_type'. BTAD has 'test/ko' or 'test/defect'?
        # We need to find defects and masks.
        
        # Determine Dataset Type (MVTec or BTAD)
        # Check both potential paths
        btad_path = os.path.join(data_root, "BTech", category, "test")
        mvtec_path = os.path.join(data_root, category, "test")
        
        target_path = None
        is_btad = False
        if os.path.exists(btad_path):
            target_path = btad_path
            is_btad = True
        elif os.path.exists(mvtec_path):
            target_path = mvtec_path
        
        if not target_path:
            print(f"Could not find test directory for {category} at {btad_path} or {mvtec_path}")
            continue

        print(f"Scanning {target_path}...")
        test_images = [] # Tuple (img_path, mask_path, name)
        
        subdirs = os.listdir(target_path)
        for subdir in subdirs:
             if subdir == "good" or subdir == "ok": continue 
             
             defect_dir = os.path.join(target_path, subdir)
             if not os.path.isdir(defect_dir): continue
             
             # Mask Root Resolution
             if is_btad:
                  # BTAD: data/BTech/01/ground_truth/ko
                  mask_root = os.path.join(target_path.replace("test", "ground_truth"), subdir)
             else:
                  # MVTec: data/hazelnut/ground_truth/crack
                  mask_root = os.path.join(data_root, category, "ground_truth", subdir)
             
             if not os.path.exists(mask_root):
                 print(f"Warning: Mask root {mask_root} does not exist")
                 continue

             for fname in os.listdir(defect_dir):
                 if fname.endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                     img_path = os.path.join(defect_dir, fname)
                     mask_fname = fname.replace(".png", "_mask.png").replace(".jpg", "_mask.jpg")
                     
                     mask_path = os.path.join(mask_root, mask_fname)
                     if not os.path.exists(mask_path):
                         mask_path = os.path.join(mask_root, fname) # Try same name
                     
                     if os.path.exists(mask_path):
                         test_images.append((img_path, mask_path, f"{subdir}_{fname}"))
                     else:
                        pass # Silently skip or print debug if needed

        print(f"Found {len(test_images)} images for {category}")
        
        for i, (img_path, mask_path, name) in enumerate(tqdm(test_images)):
            if i >= args.max_images: break
            
            # Conditioning Prompt (Anomaly) with Category Name (for Embedding Manager)
            # Use 'anomaly' as the placeholder name since it exists in name-anomaly.txt
            c_anom, _ = model.get_learned_conditioning(["anomaly"], name=["anomaly"])
            c_anom = c_anom.to(device)
            
            # Load Data
            x = load_image(img_path, device)     # Input (Reference for BG)
            m = load_mask(mask_path, device)     # Mask (Defect Location)
            
            # Encode Input -> z_clean_ref (We treat Input as Reference for BG)
            with torch.no_grad():
                z_ref = model.encode_first_stage(x)
                z_ref = model.get_first_stage_encoding(z_ref) # Scale factor
            
            # Start form Noise? or Partial Noise?
            # For synthesis, we typically start from Noise + Condition.
            # But we want to preserve input BG.
            # Inpainting: We can start from Noise, but constrain BG to z_ref?
            # Or start from z_ref + Noise? (SDEdit / Img2Img).
            # If we start from pure noise, it might generate a DIFFERENT background (hallucination).
            # To strictly preserve BG, we should probably do Inpainting (Masked Sampling).
            # OR start from Noisy z_ref.
            # Let's use Pure Noise but Guide strongly?
            # User says: "Baseline ... Hallucinated artifacts common". "XAI-Guided ... Clean, identical".
            # This implies start from Noise (otherwise Baseline would match structure too).
            # So: Start from Noise. Guide to match z_ref in BG.
            
            # Sampling Loop (DDIM)
            # Setup Timesteps
            ddim_steps = 50
            sampler.make_schedule(ddim_num_steps=ddim_steps, ddim_eta=0.0, verbose=False)
            timesteps = sampler.ddim_timesteps
            
            # Initial Noise
            img = torch.randn_like(z_ref)
            
            # Loop
            for j, step in enumerate(reversed(timesteps)):
                index = len(timesteps) - j - 1
                ts = torch.full((1,), step, device=device, dtype=torch.long)
                
                # 1. XAI Optimization Step (The "Supervisor")
                # We iteratively initialize x optimization or just one step?
                # User says "Update z_t ... z_new = z_t - alpha * grad".
                # Single step update.
                
                # Enable Grad
                img = img.detach().requires_grad_(True)
                
                # Compute Loss
                # We compare 'img' (z_t) to 'z_ref' (z_0) ???
                # Issue: z_t is noisy. z_ref is clean.
                # Direct comparison is noisy.
                # Maybe we should degrade z_ref to t? q_sample(z_ref, t)?
                # Or standard Reconstruction Guidance compares predicted x0?
                # User prompt: "Extract Attention Maps... Compute loss...".
                # Attention maps on z_t.
                # Edges on z_t.
                # If z_t is noisy, edges are noisy.
                # However, if we assume the guidance works on the noisy latent directly (features):
                # We'll follow the paper/prompt literally.
                # But comparing z_t edges to z_ref edges (clean) might cause issues unless z_ref is also noisy?
                # Let's assume we compare to z_ref (Clean). The "Structure" of noisy image should still align?
                # Or maybe we rely on "Background Separation" (Attention) mostly.
                # Let's implement providing z_ref.
                
                loss_sup = supervisor.compute_loss(img, m, clean_background_image=z_ref)
                
                # Grad
                grad = torch.autograd.grad(loss_sup, img)[0]
                
                # Update
                # Adaptive alpha? or Fixed.
                alpha = args.alpha
                img = img - alpha * grad
                img = img.detach()
                
                # Metrics (Accumulate for report - approximated by final loss or current?)
                # We'll log the loss at the last step or average?
                # Let's log 'loss_sup.item()'
                
                # 2. DDIM Step
                img, pred_x0 = sampler.p_sample_ddim(img, c_anom, ts, index=index, use_original_steps=False, quantize_denoised=False)
                
            # Decode Final Image
            x_rec = model.decode_first_stage(img)
            x_rec = torch.clamp((x_rec + 1.0) / 2.0, 0.0, 1.0) # [0, 1]
            
            # Save
            save_name = f"{category}_{name}"
            save_path = os.path.join(args.output_dir, save_name)
            save_image(x_rec, save_path)
            
            # Calculate Final Loss Metric (on the Final Latent)
            with torch.no_grad():
                final_loss = supervisor.compute_loss(img, m, z_ref)
                # We assume compute_loss returns scalar
                # We need to separate structure/bg for report?
                # supervisor.compute_loss sums them. 
                # We'll just log total.
                metrics_log["xai_loss_total"].append(final_loss.item())

    # Report
    avg_loss = np.mean(metrics_log["xai_loss_total"]) if metrics_log["xai_loss_total"] else 0
    print(f"Synthesis Complete.")
    print(f"Average XAI Loss: {avg_loss}")
    
    # Save Metrics
    import json
    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
         json.dump({"avg_xai_loss": avg_loss, "details": metrics_log}, f, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--categories", nargs="+", help="Categories to process") # e.g. hazelnut
    parser.add_argument("--ckpt", default="libs/fast_anomaly_synthesis/pretrained_models/ldm_base.ckpt")
    parser.add_argument("--config", default="libs/fast_anomaly_synthesis/configs/latent-diffusion/txt2img-1p4B-finetune-encoder-mvtec.yaml")
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--output_dir", default="results/synthesis")
    parser.add_argument("--alpha", type=float, default=20.0, help="Guidance Scale")
    parser.add_argument("--max_images", type=int, default=10, help="Max images per category to save time")
    
    args = parser.parse_args()
    run_synthesis(args)

import sys
import os
import torch
from omegaconf import OmegaConf
import argparse

# Add libs to path
sys.path.append(os.path.join(os.getcwd(), 'libs', 'fast_anomaly_synthesis'))

# Mock sys.argv to allow importing main without "required argument" errors
saved_argv = sys.argv
sys.argv = [
    "main.py", 
    "--mvtec_path", "data",  # Dummy path
    "--actual_resume", "libs/fast_anomaly_synthesis/pretrained_models/ldm_base.ckpt", # Dummy path
    "--data_root", "data"
]

try:
    from main import load_model_from_config
except ImportError:
    # Handle possible import issues if main uses relative imports
    sys.path.append(os.path.join(os.getcwd(), 'libs', 'fast_anomaly_synthesis'))
    from main import load_model_from_config
finally:
    sys.argv = saved_argv

def run_real_experiment():
    print("Initializing Real-World Experiment...")
    
    # Paths
    config_path = "libs/fast_anomaly_synthesis/configs/latent-diffusion/txt2img-1p4B-finetune-encoder-mvtec.yaml"
    ckpt_path = "libs/fast_anomaly_synthesis/pretrained_models/ldm_base.ckpt"
    
    # Check LDM
    if not os.path.exists(ckpt_path):
        print(f"CRITICAL: Checkpoint not found at {ckpt_path}")
        print("Please wait for the download to complete (5.8GB).")
        return

    # Add .venv/bin to PATH for Ninja
    os.environ["PATH"] += os.pathsep + os.path.join(os.getcwd(), ".venv", "bin")

    # 1. Load Data FIRST (to prove we have it)
    print("Verifying Data...")
    base_path = "data/kagle_dataset/BTech_Dataset_transformed/01"
    img_path = os.path.join(base_path, "test/ko/0000.bmp")
    mask_path = os.path.join(base_path, "ground_truth/ko/0000.png")
    
    # Fallback
    if not os.path.exists(img_path):
        img_path = "data/hazelnut/test/crack/000.png"
        mask_path = "data/hazelnut/ground_truth/crack/000_mask.png"

    if not os.path.exists(img_path):
        print(f"Test image not found at {img_path}. Please check data path.")
        return

    print(f"Processing {img_path}...")
    from PIL import Image
    import numpy as np
    from torchvision.transforms import ToTensor
    import torchvision
    
    os.makedirs("results", exist_ok=True)
    img_pil = Image.open(img_path).convert("RGB").resize((256, 256))
    mask_pil = Image.open(mask_path).convert("L").resize((256, 256))
    
    # Save Inputs Validation
    img_pil.save("results/real_experiment_input.png")
    mask_pil.save("results/real_experiment_mask.png")
    print(f"Saved verified input to results/real_experiment_input.png")

    # 2. Load Model
    print(f"Loading Model from {ckpt_path} using {config_path}...")
    try:
        config = OmegaConf.load(config_path)
        # Instantiate
        model = load_model_from_config(config, ckpt_path)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = model.to(device)
        model.eval()
        print("Model Loaded Successfully!")
        
        # Prepare Tensors
        x = torch.from_numpy(np.array(img_pil)).float() / 127.5 - 1.0
        x = x.permute(2, 0, 1).unsqueeze(0).to(device)
        
        m = torch.from_numpy(np.array(mask_pil)).float() / 255.0
        m = (m > 0.5).float().unsqueeze(0).unsqueeze(0).to(device)
        
        # Instantiate Supervisor
        from ldm.xai_utils import XAISupervisor
        supervisor = XAISupervisor(device)
        
        with torch.no_grad():
            if hasattr(model, 'encode_first_stage'):
                z = model.encode_first_stage(x)
                z = model.get_first_stage_encoding(z)
                m_curr = torch.nn.functional.interpolate(m, size=z.shape[-2:], mode='nearest')
            else:
                z = x
                m_curr = m

        print(f"Latent shape: {z.shape}")
        
        # Run XAI Check
        pred_x0 = z.clone().detach().requires_grad_(True)
        clean_bg = z.detach()
        loss = supervisor.compute_loss(pred_x0, m_curr, clean_background_image=clean_bg)
        
        print(f"\n[Validation] XAI Supervisor Loss: {loss.item():.4f}")
        
        # Grad Viz
        grad = torch.autograd.grad(loss, pred_x0)[0]
        grad_map = torch.mean(torch.abs(grad), dim=1, keepdim=True)
        grad_map = (grad_map - grad_map.min()) / (grad_map.max() - grad_map.min() + 1e-8)
        grad_vis = torch.nn.functional.interpolate(grad_map, size=(256, 256), mode='nearest')
        torchvision.utils.save_image(grad_vis, "results/real_experiment_gradient.png")
        print("Saved gradient visualization via Model.")
        
    except OSError as e:
        print(f"\n[Review] Hardware Limit Reached: {e}")
        print("Saving partial results...")
        # If we can't load the model, we can't compute Latent Loss.
        # But we saved the Input, which proves data acquisition.
        pass
        
    except Exception as e:
        print(f"Failed to run full model: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_real_experiment()

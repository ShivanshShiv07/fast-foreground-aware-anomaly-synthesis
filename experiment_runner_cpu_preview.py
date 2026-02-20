import argparse
import os
import sys

import numpy as np
from PIL import Image
import torch
from omegaconf import OmegaConf
import torchvision

# Add libs to path
sys.path.append(os.path.join(os.getcwd(), "libs", "fast_anomaly_synthesis"))

# Mock sys.argv to allow importing main without "required argument" errors
_saved_argv = sys.argv
sys.argv = [
    "main.py",
    "--mvtec_path", "data",
    "--actual_resume", "libs/fast_anomaly_synthesis/pretrained_models/ldm_base.ckpt",
    "--data_root", "data",
]

try:
    from main import load_model_from_config
finally:
    sys.argv = _saved_argv

from ldm.xai_utils import XAISupervisor


def _list_images(folder):
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    files = []
    for name in os.listdir(folder):
        if os.path.splitext(name)[1].lower() in exts:
            files.append(name)
    return sorted(files)


def run_cpu_preview(
    data_root="data",
    category="hazelnut",
    defect="crack",
    limit=3,
    out_dir="results/cpu_preview",
    device="cpu",
):
    print("CPU preview run")
    print(f"Dataset: {category}/{defect}")
    print(f"Limit: {limit}")
    print(f"Device: {device}")

    img_dir = os.path.join(data_root, category, "test", defect)
    mask_dir = os.path.join(data_root, category, "ground_truth", defect)

    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"Image folder not found: {img_dir}")
    if not os.path.isdir(mask_dir):
        raise FileNotFoundError(f"Mask folder not found: {mask_dir}")

    os.makedirs(out_dir, exist_ok=True)

    # Load model once
    config_path = "libs/fast_anomaly_synthesis/configs/latent-diffusion/txt2img-1p4B-finetune-encoder-mvtec.yaml"
    ckpt_path = "libs/fast_anomaly_synthesis/pretrained_models/ldm_base.ckpt"

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"Loading model from {ckpt_path}...")
    config = OmegaConf.load(config_path)
    model = load_model_from_config(config, ckpt_path)
    model = model.to(device)
    model.eval()
    supervisor = XAISupervisor(device)

    images = _list_images(img_dir)[:limit]
    if not images:
        raise RuntimeError(f"No images found in {img_dir}")

    summary_lines = []
    for name in images:
        stem = os.path.splitext(name)[0]
        img_path = os.path.join(img_dir, name)
        mask_path = os.path.join(mask_dir, f"{stem}_mask.png")

        if not os.path.exists(mask_path):
            print(f"Skipping {img_path} (missing mask: {mask_path})")
            continue

        print(f"Processing {img_path}...")

        img_pil = Image.open(img_path).convert("RGB").resize((256, 256))
        mask_pil = Image.open(mask_path).convert("L").resize((256, 256))

        # Save inputs
        img_out = os.path.join(out_dir, f"{category}_{defect}_{stem}_input.png")
        mask_out = os.path.join(out_dir, f"{category}_{defect}_{stem}_mask.png")
        img_pil.save(img_out)
        mask_pil.save(mask_out)

        # Prepare tensors
        x = torch.from_numpy(np.array(img_pil)).float() / 127.5 - 1.0
        x = x.permute(2, 0, 1).unsqueeze(0).to(device)

        m = torch.from_numpy(np.array(mask_pil)).float() / 255.0
        m = (m > 0.5).float().unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            if hasattr(model, "encode_first_stage"):
                z = model.encode_first_stage(x)
                z = model.get_first_stage_encoding(z)
                m_curr = torch.nn.functional.interpolate(m, size=z.shape[-2:], mode="nearest")
            else:
                z = x
                m_curr = m

        pred_x0 = z.clone().detach().requires_grad_(True)
        clean_bg = z.detach()
        loss = supervisor.compute_loss(pred_x0, m_curr, clean_background_image=clean_bg)

        grad = torch.autograd.grad(loss, pred_x0)[0]
        grad_map = torch.mean(torch.abs(grad), dim=1, keepdim=True)
        grad_map = (grad_map - grad_map.min()) / (grad_map.max() - grad_map.min() + 1e-8)
        grad_vis = torch.nn.functional.interpolate(grad_map, size=(256, 256), mode="nearest")

        grad_out = os.path.join(out_dir, f"{category}_{defect}_{stem}_gradient.png")
        torchvision.utils.save_image(grad_vis, grad_out)

        summary_lines.append(f"{name}\tloss={loss.item():.6f}\t{grad_out}")

    summary_path = os.path.join(out_dir, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines) + "\n")

    print(f"Done. Summary: {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CPU preview run for XAI-Guided FAST")
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--category", default="hazelnut")
    parser.add_argument("--defect", default="crack")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--out_dir", default="results/cpu_preview")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    run_cpu_preview(
        data_root=args.data_root,
        category=args.category,
        defect=args.defect,
        limit=args.limit,
        out_dir=args.out_dir,
        device=args.device,
    )

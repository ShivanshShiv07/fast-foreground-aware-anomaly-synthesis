import argparse
import os
from glob import glob

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageFilter
import tifffile as tiff
from matplotlib import cm


def _resize_square(img, size):
    if size is None:
        return img
    return ImageOps.fit(img, (size, size), method=Image.BICUBIC, centering=(0.5, 0.5))


def _normalize_map(arr, method="percentile", pmin=1.0, pmax=99.0):
    if method == "minmax":
        mn, mx = float(arr.min()), float(arr.max())
    else:
        mn, mx = np.percentile(arr, [pmin, pmax]).astype(np.float32)
    if mx - mn < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - mn) / (mx - mn), 0.0, 1.0)


def _apply_colormap(norm, cmap_name="viridis"):
    cmap = cm.get_cmap(cmap_name)
    rgba = cmap(norm)  # HxWx4 float 0..1
    rgb = (rgba[..., :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def _load_map(path, size, blur=2.0, cmap="viridis", norm="percentile", pmin=1.0, pmax=99.0, overlay=None, alpha=0.5):
    arr = tiff.imread(path).astype(np.float32)
    norm_arr = _normalize_map(arr, method=norm, pmin=pmin, pmax=pmax)
    gray = Image.fromarray((norm_arr * 255).astype(np.uint8), mode="L")
    if blur and blur > 0:
        gray = gray.filter(ImageFilter.GaussianBlur(radius=blur))
    gray = _resize_square(gray, size)
    heat = _apply_colormap(np.array(gray).astype(np.float32) / 255.0, cmap_name=cmap)
    if overlay is not None:
        overlay = _resize_square(overlay, size)
        return Image.blend(overlay, heat, alpha=alpha)
    return heat


def _load_mask(path, size):
    if path and os.path.exists(path):
        img = Image.open(path).convert("L")
    else:
        img = Image.new("L", (size or 256, size or 256), 0)
    img = _resize_square(img, size)
    return img.convert("RGB")


def _load_rgb(path, size):
    img = Image.open(path).convert("RGB")
    img = _resize_square(img, size)
    return img


def _get_font(size=16):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    except Exception:
        return ImageFont.load_default()


def _make_panel_header(labels, width, height=30):
    header = Image.new("RGB", (width, height), color="white")
    draw = ImageDraw.Draw(header)
    font = _get_font(16)
    cell_w = width // len(labels)
    for i, label in enumerate(labels):
        try:
            bbox = draw.textbbox((0, 0), label, font=font)
            text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        except Exception:
            # Fallback for older Pillow
            text_w, text_h = font.getsize(label)
        x = i * cell_w + (cell_w - text_w) // 2
        y = (height - text_h) // 2
        draw.text((x, y), label, fill="black", font=font)
    return header


def _iter_mvtec_samples(data_root):
    categories = []
    for name in sorted(os.listdir(data_root)):
        if name.startswith("."):
            continue
        test_dir = os.path.join(data_root, name, "test")
        if os.path.isdir(test_dir):
            categories.append(name)

    for category in categories:
        test_root = os.path.join(data_root, category, "test")
        gt_root = os.path.join(data_root, category, "ground_truth")
        for defect in sorted(os.listdir(test_root)):
            img_dir = os.path.join(test_root, defect)
            if not os.path.isdir(img_dir):
                continue
            files = sorted(glob(os.path.join(img_dir, "*.png")))
            for img_path in files:
                file_id = os.path.splitext(os.path.basename(img_path))[0]
                if defect == "good":
                    mask_path = None
                else:
                    candidates = [
                        os.path.join(gt_root, defect, f"{file_id}_mask.png"),
                        os.path.join(gt_root, defect, f"{file_id}.png"),
                    ]
                    mask_path = next((p for p in candidates if os.path.exists(p)), None)
                yield category, defect, img_path, mask_path


def _iter_btad_samples(btad_root):
    categories = []
    if os.path.isdir(btad_root):
        for name in sorted(os.listdir(btad_root)):
            if name.startswith("."):
                continue
            test_dir = os.path.join(btad_root, name, "test")
            if os.path.isdir(test_dir):
                categories.append(name)

    for category in categories:
        test_root = os.path.join(btad_root, category, "test")
        gt_root = os.path.join(btad_root, category, "ground_truth")
        for defect in sorted(os.listdir(test_root)):
            img_dir = os.path.join(test_root, defect)
            if not os.path.isdir(img_dir):
                continue
            files = sorted(glob(os.path.join(img_dir, "*.bmp"))) + sorted(glob(os.path.join(img_dir, "*.png")))
            for img_path in files:
                file_id = os.path.splitext(os.path.basename(img_path))[0]
                if defect == "ok":
                    mask_path = None
                else:
                    candidates = [
                        os.path.join(gt_root, "ko", f"{file_id}.png"),
                        os.path.join(gt_root, defect, f"{file_id}.png"),
                    ]
                    mask_path = next((p for p in candidates if os.path.exists(p)), None)
                yield category, defect, img_path, mask_path


def generate_figures(
    dataset,
    data_root,
    btad_root,
    ours_root,
    baseline_root,
    out_root,
    size=256,
    add_header=True,
    blur=2.0,
    cmap="viridis",
    norm="percentile",
    pmin=1.0,
    pmax=99.0,
    overlay=True,
    alpha=0.5,
):
    if dataset == "mvtec":
        iterator = _iter_mvtec_samples(data_root)
    else:
        iterator = _iter_btad_samples(btad_root)

    labels = ["Original", "Mask", "Baseline (FAST)", "Ours (XAI)"]

    for category, defect, img_path, mask_path in iterator:
        file_id = os.path.splitext(os.path.basename(img_path))[0]
        ours_path = os.path.join(ours_root, category, "test", defect, f"{file_id}.tiff")
        base_path = os.path.join(baseline_root, category, "test", defect, f"{file_id}.tiff")

        if not os.path.exists(ours_path) or not os.path.exists(base_path):
            continue

        orig = _load_rgb(img_path, size)
        mask = _load_mask(mask_path, size)
        base = _load_map(
            base_path,
            size,
            blur=blur,
            cmap=cmap,
            norm=norm,
            pmin=pmin,
            pmax=pmax,
            overlay=orig if overlay else None,
            alpha=alpha,
        )
        ours = _load_map(
            ours_path,
            size,
            blur=blur,
            cmap=cmap,
            norm=norm,
            pmin=pmin,
            pmax=pmax,
            overlay=orig if overlay else None,
            alpha=alpha,
        )

        panels = [orig, mask, base, ours]
        w, h = panels[0].size
        grid = Image.new("RGB", (w * 4, h), color="white")
        for i, p in enumerate(panels):
            grid.paste(p, (i * w, 0))

        if add_header:
            header = _make_panel_header(labels, w * 4, height=30)
            full = Image.new("RGB", (w * 4, h + header.size[1]), color="white")
            full.paste(header, (0, 0))
            full.paste(grid, (0, header.size[1]))
        else:
            full = grid

        out_dir = os.path.join(out_root, category, defect)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{file_id}.png")
        full.save(out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate 4-panel figures for all samples.")
    parser.add_argument("--dataset", choices=["mvtec", "btad"], required=True)
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--btad_root", default="data/btad/BTech_Dataset_transformed")
    parser.add_argument("--ours_root", required=True)
    parser.add_argument("--baseline_root", required=True)
    parser.add_argument("--out_root", required=True)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--no_header", action="store_true")
    parser.add_argument("--blur", type=float, default=2.0)
    parser.add_argument("--cmap", default="viridis")
    parser.add_argument("--norm", default="percentile", choices=["percentile", "minmax"])
    parser.add_argument("--pmin", type=float, default=1.0)
    parser.add_argument("--pmax", type=float, default=99.0)
    parser.add_argument("--no_overlay", action="store_true")
    parser.add_argument("--alpha", type=float, default=0.5)
    args = parser.parse_args()

    generate_figures(
        dataset=args.dataset,
        data_root=args.data_root,
        btad_root=args.btad_root,
        ours_root=args.ours_root,
        baseline_root=args.baseline_root,
        out_root=args.out_root,
        size=args.size,
        add_header=not args.no_header,
        blur=args.blur,
        cmap=args.cmap,
        norm=args.norm,
        pmin=args.pmin,
        pmax=args.pmax,
        overlay=not args.no_overlay,
        alpha=args.alpha,
    )

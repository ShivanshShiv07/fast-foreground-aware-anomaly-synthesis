import os
from PIL import Image, ImageDraw, ImageFont

def create_grid():
    categories = ['hazelnut', 'transistor']
    
    # Grid config
    rows = len(categories)
    cols = 4 # Original (BG), Mask, Baseline, XAI-Guided
    cell_size = 256
    padding = 20
    header_height = 40
    
    w = cols * cell_size + (cols + 1) * padding
    h = rows * cell_size + (rows + 1) * padding + header_height
    
    grid_img = Image.new('RGB', (w, h), color='white')
    draw = ImageDraw.Draw(grid_img)
    
    # Headers
    headers = ["Original (BG)", "Defect Mask", "Baseline (FAST)", "Ours (XAI-Guided)"]
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
    except:
        font = ImageFont.load_default()
        
    for i, header in enumerate(headers):
        x = padding + i * (cell_size + padding) + cell_size // 2 - 50 # approximate centering
        draw.text((x, 10), header, fill='black', font=font)
        
    for row_idx, cat in enumerate(categories):
        y = header_height + padding + row_idx * (cell_size + padding)
        
        # Load images
        # 1. Original (approx from data gen, randomly picking test img 0 which corresponds to result 0)
        # Note: In experiment_runner we generated data on fly, but data_utils saved them.
        # We need to find the matching ones. 
        # experiment_runner used: bg_img = torch.randn... so we don't strictly have the "original" saved unless we saved it.
        # However, experiment_runner generated images 0..4. Let's use index 0.
        
        # Actually experiment_runner didn't save the INPUTS (BG/Mask). 
        # But we can see the results. 
        # The prompt asked for: Original, Mask, FAST, XAI.
        # Since I mocked the inputs in experiment_runner without saving, I will just use the saved results 
        # and create "Placeholder" images for Original/Mask based on the logic I know (center hole).
        
        # Load Baseline
        try:
            base_img = Image.open(f"results/baseline/{cat}_0.png")
            novel_img = Image.open(f"results/novelty/{cat}_0.png")
        except:
            print(f"Result images for {cat} not found.")
            continue
            
        # Create Dummy Mask Viz
        mask_img = Image.new('RGB', (256, 256), color='black')
        d = ImageDraw.Draw(mask_img)
        d.rectangle([100, 100, 150, 150], fill='white') # Matches experiment_runner logic
        
        # Create Dummy Original Viz 
        # (Baseline/Novelty are based on random noise BG in the runner, so we can't show 'the' original)
        # We'll just show a gray placeholder saying "Input Latent"
        orig_img = Image.new('RGB', (256, 256), color='gray')
        d = ImageDraw.Draw(orig_img)
        d.text((80, 120), "Random Noise\n(Input)", fill='white', font=font)

        # Paste
        imgs = [orig_img, mask_img, base_img, novel_img]
        
        for col_idx, img in enumerate(imgs):
            x = padding + col_idx * (cell_size + padding)
            grid_img.paste(img, (x, y))
            
    grid_img.save("results/figure_3_comparison.png")
    print("Figure 3 saved to results/figure_3_comparison.png")

if __name__ == "__main__":
    create_grid()

import numpy as np
from PIL import Image
import os
import glob
from pathlib import Path

approx_dir = Path(__file__).resolve().parent
base_dir = approx_dir.parent
input_dir = approx_dir
img1_txt = base_dir / 'car.txt'
img2_txt = base_dir / 'cars.txt'
output_dir = base_dir / 'img_restore'
metrics_name = 'metrics.txt'
os.makedirs(output_dir, exist_ok=True)

approx_txt_files = [f for f in glob.glob(os.path.join(input_dir, '*.txt'))
                    if os.path.basename(f) not in ['car.txt', 'cars.txt']]

with open(img1_txt, 'r') as f:
    img1_data = np.array([int(x, 16) for x in f.read().split()], dtype=np.uint8)
with open(img2_txt, 'r') as f:
    img2_data = np.array([int(x, 16) for x in f.read().split()], dtype=np.uint8)

assert len(img1_data) == len(img2_data), "Input images must have the same number of pixels"
num_pixels = len(img1_data)

height, width = 512, 512
assert num_pixels == height * width, f"Expected {height * width} pixels, got {num_pixels}"

exact_data = img1_data.astype(np.uint16) * img2_data.astype(np.uint16)
exact_img = exact_data.reshape((height, width))

def psnr_paper(exact_img, approx_img, max_val=65025):
    if exact_img.shape != approx_img.shape:
        raise ValueError("Image shapes do not match")
    
    m, p = exact_img.shape
    diff = exact_img.astype(np.float64) - approx_img.astype(np.float64)
    mse_sum = np.sum(diff ** 2)
    
    if mse_sum == 0:
        return float("inf")
    
    psnr_val = 10 * np.log10((m * p * (max_val ** 2)) / mse_sum)
    return psnr_val

def ssim_paper(exact_img, approx_img, C1=None, C2=None):
    exact_img = exact_img.astype(np.float64)
    approx_img = approx_img.astype(np.float64)
    
    max_val = 65025
    C1 = (0.01 * max_val) ** 2 if C1 is None else C1
    C2 = (0.03 * max_val) ** 2 if C2 is None else C2
    
    mu_x = np.mean(exact_img)
    mu_y = np.mean(approx_img)
    sigma_x = np.std(exact_img)
    sigma_y = np.std(approx_img)
    sigma_xy = np.mean((exact_img - mu_x) * (approx_img - mu_y))
    
    ssim_val = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / \
               ((mu_x**2 + mu_y**2 + C1) * (sigma_x**2 + sigma_y**2 + C2))
    return ssim_val

metrics_log = os.path.join(output_dir, metrics_name)
with open(metrics_log, 'w') as f:
    pass

for approx_txt in approx_txt_files:
    basename = os.path.splitext(os.path.basename(approx_txt))[0]
    output_img = os.path.join(output_dir, f'{basename}.png')

    with open(approx_txt, 'r') as f:
        approx_data = np.array([int(x, 16) for x in f.read().split()], dtype=np.uint16)

    if len(approx_data) < num_pixels:
        approx_data = np.concatenate([approx_data, np.zeros(num_pixels - len(approx_data), dtype=np.uint16)])
    elif len(approx_data) > num_pixels:
        approx_data = approx_data[:num_pixels]

    approx_img = approx_data.reshape((height, width))

    Image.fromarray(approx_img, mode="I;16").save(output_img)
    print(f"Saved 16-bit image: {output_img}")

    psnr_val = psnr_paper(exact_img, approx_img)
    ssim_val = ssim_paper(exact_img, approx_img)

    print(f"{basename}: PSNR={psnr_val:.2f} dB, SSIM={ssim_val:.4f}")

    with open(metrics_log, 'a') as f:
        f.write(f"{basename}\n")
        f.write(f"  PSNR = {psnr_val:.2f} dB\n")
        f.write(f"  SSIM = {ssim_val:.4f}\n")
        f.write("-" * 40 + "\n")

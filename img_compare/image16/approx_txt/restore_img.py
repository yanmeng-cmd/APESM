import numpy as np
from PIL import Image
import os
import glob
from pathlib import Path

approx_dir = Path(__file__).resolve().parent
base_dir = approx_dir.parent
input_dir = approx_dir
output_dir = base_dir / 'img_restore'
imgA_txt = base_dir / 'flower.txt'
imgB_txt = base_dir / 'wind.txt'
metrics_name = 'metrics.txt'
os.makedirs(output_dir, exist_ok=True)

WIDTH, HEIGHT = 768, 512

txt_files = [f for f in glob.glob(os.path.join(input_dir, '*.txt'))
             if os.path.basename(f) not in ['flower.txt', 'wind.txt']]

def psnr_paper(exact_img, approx_img, max_val=65535 * 65535):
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
    
    max_val = 65535 * 65535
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

def load_txt_image(txt_path):
    data = []
    with open(txt_path, 'r') as f:
        for line in f:
            data.extend(int(val) for val in line.strip().split())
    data = np.array(data, dtype=np.uint16)
    expected_size = WIDTH * HEIGHT
    if data.size != expected_size:
        raise ValueError(f"{txt_path} has {data.size} pixels, expected {expected_size}")
    return data.reshape((HEIGHT, WIDTH))

grayA16 = load_txt_image(imgA_txt)
grayB16 = load_txt_image(imgB_txt)

ideal = (grayA16.astype(np.uint32) * grayB16.astype(np.uint32))

metrics_log = output_dir / metrics_name
open(metrics_log, 'w').close()

for txt_file in txt_files:
    basename = os.path.splitext(os.path.basename(txt_file))[0]
    output_img_path = output_dir / f'{basename}.png'

    output_data = []
    with open(txt_file, 'r') as f:
        for line in f:
            pixels = [int(val) for val in line.strip().split()]
            output_data.extend(pixels)

    output_data = np.array(output_data, dtype=np.uint32)
    expected_size = WIDTH * HEIGHT
    if output_data.size < expected_size:
        output_data = np.concatenate([output_data, np.zeros(expected_size - output_data.size, dtype=np.uint32)])
    elif output_data.size > expected_size:
        output_data = output_data[:expected_size]
    output_data = output_data.reshape((HEIGHT, WIDTH))

    # Normalize for preview image export.
    output_gray = ((output_data / output_data.max()) * 255).astype(np.uint8)

    Image.fromarray(output_gray, mode='L').save(output_img_path)
    psnr_val = psnr_paper(ideal, output_data)
    ssim_val = ssim_paper(ideal, output_data)

    print(f"{basename}: PSNR={psnr_val:.2f} dB, SSIM={ssim_val:.4f}")

    with open(metrics_log, 'a') as f:
        f.write(f"{basename}: PSNR={psnr_val:.2f}, SSIM={ssim_val:.4f}\n")

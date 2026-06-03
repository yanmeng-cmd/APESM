import numpy as np
from PIL import Image
import os
from pathlib import Path

img_files = ['flower.png', 'wind.png']
base_dir = Path(__file__).resolve().parent
output_dir = base_dir

def gray_to_16bit(img_path):
    img = Image.open(img_path)
    img = img.resize((768, 512))

    gray = np.array(img, dtype=np.uint16)
    assert gray.ndim == 2, f"{img_path.name} must be grayscale"
    gray16 = (gray << 8) | gray
    return gray16

for img_file in img_files:
    gray16 = gray_to_16bit(base_dir / img_file)

    output_file = os.path.join(output_dir, os.path.splitext(img_file)[0] + '.txt')
    with open(output_file, 'w') as f:
        for row in gray16:
            f.write(' '.join(str(val) for val in row) + '\n')
    print(f"Saved {output_file}")

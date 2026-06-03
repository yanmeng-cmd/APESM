from pathlib import Path

from PIL import Image
import numpy as np

images = ["cars.tiff", "car.tiff"]
base_dir = Path(__file__).resolve().parent

for img_file in images:
    img = Image.open(base_dir / img_file)
    arr = np.array(img, dtype=np.uint8)
    assert arr.ndim == 2, f"{img_file} must be grayscale"

    h, w = arr.shape
    assert h == 512 and w == 512, f"{img_file} must be 512x512"

    flat_arr = arr.flatten()
    txt_path = base_dir / f"{Path(img_file).stem}.txt"

    with open(txt_path, "w") as f:
        for val in flat_arr:
            f.write(f"{val:02X}\n")

    print(f"Saved {txt_path} ({len(flat_arr)} pixels)")

"""ImageNet-1K validation for the ONNX Model Zoo quantized ResNet-50."""
import numpy as np
from PIL import Image

from drivers.onnx_model import open_model, verify

OP = "QLinearConv"
COUNT = 53
OUTPUT = "resnetv17_dense0_fwd"


def dataset(ctx, limit):
    root = ctx.asset("dataset")
    synsets = [line.split()[0] for line in ctx.asset("labels").read_text().splitlines()]
    if len(synsets) != 1000 or set(synsets) != {p.name for p in root.iterdir() if p.is_dir()}:
        raise ValueError("ImageNet class folders and model index mapping differ")
    samples = [(path, i) for i, synset in enumerate(synsets)
               for path in sorted((root / synset).iterdir()) if path.suffix.lower() in (".jpg", ".jpeg")]
    if len(samples) != ctx.model["samples"]:
        raise ValueError(f"Expected {ctx.model['samples']} ImageNet images, found {len(samples)}")
    return samples[:limit]


def input_image(path):
    with Image.open(path) as original:
        original = original.convert("RGB")
        w, h = original.size
        scaled = original.resize((int(w * 256 / min(w,h)), int(h * 256 / min(w,h))),
                                 Image.Resampling.BILINEAR)
        x, y = (scaled.width - 224) // 2, (scaled.height - 224) // 2
        pixels = np.asarray(scaled.crop((x,y,x+224,y+224)), dtype=np.float32) / np.float32(255)
    pixels = (pixels - np.array([.485,.456,.406], np.float32)) / np.array([.229,.224,.225], np.float32)
    return np.ascontiguousarray(pixels.transpose(2,0,1)[None])


def exact(ctx):
    path, _ = dataset(ctx, 1)[0]
    result = verify(ctx, OP, COUNT, {"data": input_image(path)}, OUTPUT)
    result["sample_selection"] = {"images": [str(path.relative_to(ctx.asset("dataset")))]}
    return result


def evaluate(ctx, mode):
    inputs = dataset(ctx, 1 if ctx.smoke else ctx.model["samples"])
    session, _, counter = open_model(ctx, OP, COUNT, mode)
    correct = 0
    for path, label in inputs:
        output, = session.run([OUTPUT], {"data": input_image(path)})
        correct += int(output.argmax() == label)
    calls = counter.calls() if counter else 0
    if counter and calls != COUNT * len(inputs):
        raise AssertionError(f"ResNet-50 expected {COUNT} APESM convolutions per image, got {calls} calls")
    cnt = counter.multiplies() if counter else 0
    return {"samples": len(inputs), "top1": correct / len(inputs), "convolution_calls": calls,
            "sample_selection": {"images": [str(path.relative_to(ctx.asset("dataset")))
                                             for path, _ in inputs]},
            "replaced_multiplications": cnt, "target_multiplications": cnt if counter else None}

"""Sweep a per-tensor scale at the first SSD-MobileNetV1 depthwise layer."""
import argparse
from collections import defaultdict
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import struct

import numpy as np
from pycocotools.coco import COCO
import torch

from drivers import mobilenetv1 as mobile
from run import sha256, write_json
from training.mobile.classification_top1 import corners, ground_truth, match_anchors
from training.mobile.diagnose import Postprocess, load_rows
from training.mobile.model import MobileSSD
from training.mobile.train import context, make_kernel, positive


def depthwise_layer(model):
    (layer,) = (layer for layer in model.layers if "/Conv2d_1_depthwise/" in layer.name)
    if not layer.depthwise or layer.weight.numel() != 216:
        raise ValueError("Expected the first 216-weight depthwise layer")
    return layer


def rounded(values):
    return np.sign(values) * np.floor(np.abs(values) + 0.5)


def set_scalar_scale(data, tensor, scale):
    quant = tensor.Quantization()
    if quant.ScaleLength() != 1:
        raise ValueError("Expected a per-tensor quantization scale")
    offset = quant._tab.Vector(quant._tab.Offset(8))
    struct.pack_into("<f", data, offset, scale)


def write_buffer(data, model, tensor_id, array):
    tensor = model.flat.Buffers(model.buffers[tensor_id])
    offset = tensor._tab.Vector(tensor._tab.Offset(4))
    raw = array.tobytes()
    if tensor.DataLength() != len(raw):
        raise ValueError("Quantization must preserve the tensor's storage size")
    data[offset:offset + len(raw)] = raw


def export_candidate(model, factor, destination):
    layer = depthwise_layer(model)
    graph = model.flat.Subgraphs(0)
    weights, biases = layer.quantized_weights()
    sw = float(np.float32(layer.sw * factor))
    sb = float(np.float32(layer.sx * sw))
    weight_codes = rounded((weights.numpy().astype(np.float64) - layer.zw) * (layer.sw / sw)) + layer.zw
    bias_codes = rounded(biases.numpy().astype(np.float64) * (layer.sb / sb))
    if np.any(np.abs(bias_codes) > layer.bias_limit):
        raise ValueError("New scale exceeds the layer's accumulator headroom")
    clipped = int(np.count_nonzero((weight_codes < 0) | (weight_codes > 255)))
    weight_codes = weight_codes.clip(0, 255).astype("u1")
    bias_codes = bias_codes.astype("<i4")
    data = bytearray(model.original)
    for index, scale, codes in ((layer.filter, sw, weight_codes), (layer.bias_id, sb, bias_codes)):
        set_scalar_scale(data, graph.Tensors(index), scale)
        write_buffer(data, model, index, codes)
    destination.write_bytes(data)
    reparsed = MobileSSD(destination)
    changed = depthwise_layer(reparsed)
    if (changed.sw, changed.sb) != (sw, sb) or (changed.sx, changed.sy) != (layer.sx, layer.sy):
        raise AssertionError("Serialized scales do not match the candidate")
    actual_weight, actual_bias = changed.quantized_weights()
    np.testing.assert_array_equal(actual_weight.numpy(), weight_codes)
    np.testing.assert_array_equal(actual_bias.numpy(), bias_codes)
    for current, original in zip(reparsed.layers, model.layers, strict=True):
        if original.name == layer.name:
            continue
        if (current.sx, current.sy, current.sw, current.sb, current.quant) != (
                original.sx, original.sy, original.sw, original.sb, original.quant):
            raise AssertionError(f"Unexpected scale change in {current.name}")
        for value, old in zip(current.quantized_weights(), original.quantized_weights(), strict=True):
            torch.testing.assert_close(value, old, rtol=0, atol=0)
    return reparsed, {
        "factor": factor, "weight_scale": sw, "bias_scale": sb,
        "changed_weight_codes": int(np.count_nonzero(weight_codes != weights.numpy())),
        "clipped_weights": clipped, "sha256": sha256(destination),
    }


def export_activation_candidate(model, factor, destination):
    layer = depthwise_layer(model)
    stem = model.layers[0]
    graph = model.flat.Subgraphs(0)
    consumer_count = sum(int(np.count_nonzero(graph.Operators(i).InputsAsNumpy() == stem.output))
                         for i in range(graph.OperatorsLength()))
    if stem.output != layer.source or consumer_count != 1 or stem.sy != layer.sx:
        raise ValueError("Expected the stem output to feed only the first depthwise layer")
    sx = float(np.float32(layer.sx * factor))
    sb = float(np.float32(sx * layer.sw))
    _, original_bias = layer.quantized_weights()
    bias_codes = rounded(original_bias.numpy().astype(np.float64) * (layer.sb / sb))
    if np.any(np.abs(bias_codes) > layer.bias_limit):
        raise ValueError("New activation scale exceeds the accumulator headroom")
    bias_codes = bias_codes.astype("<i4")
    data = bytearray(model.original)
    set_scalar_scale(data, graph.Tensors(layer.source), sx)
    set_scalar_scale(data, graph.Tensors(layer.bias_id), sb)
    write_buffer(data, model, layer.bias_id, bias_codes)
    destination.write_bytes(data)
    reparsed = MobileSSD(destination)
    changed = depthwise_layer(reparsed)
    if (reparsed.layers[0].sy, changed.sx, changed.sb) != (sx, sx, sb):
        raise AssertionError("Stem, depthwise and bias scale changes are inconsistent")
    for new, old in zip(reparsed.layers, model.layers, strict=True):
        expected = old.sx, old.sy, old.sw, old.sb
        if old.name == stem.name:
            expected = old.sx, sx, old.sw, old.sb
        if old.name == layer.name:
            expected = sx, old.sy, old.sw, sb
        if (new.sx, new.sy, new.sw, new.sb) != expected or new.quant[:3] != old.quant[:3]:
            raise AssertionError(f"Unexpected quantization change in {old.name}")
        weight, bias = new.quantized_weights()
        old_weight, old_bias = old.quantized_weights()
        torch.testing.assert_close(weight, old_weight, rtol=0, atol=0)
        np.testing.assert_array_equal(bias.numpy(), bias_codes if old.name == layer.name else old_bias.numpy())
    return reparsed, {
        "factor": factor, "activation_scale": sx, "bias_scale": sb,
        "stem_max_representable_activation": (reparsed.layers[0].quant[-1] - stem.zo) * sx,
        "changed_bias_codes": int(np.count_nonzero(bias_codes != original_bias.numpy())),
        "sha256": sha256(destination),
    }


def evaluate(ctx, rows, models, paths, kernel, device, *, verify_delegate=True, details=False,
             truth=None, observe=None):
    ids = [row["id"] for row in rows]
    if truth is None:
        with redirect_stdout(io.StringIO()):
            truth = COCO(str(ctx.asset("annotations")))
    wanted = set(ids)
    annotations = defaultdict(list)
    for row in truth.anns.values():
        if row["image_id"] in wanted and not row["iscrowd"]:
            annotations[row["image_id"]].append(row)
    categories = set(truth.getCatIds())
    category_ids = np.asarray(sorted(categories))
    foreground = torch.as_tensor(category_ids, device=device)
    labels = ctx.asset("labels").read_text().splitlines()
    first_model = next(iter(models.values()))
    anchors = corners(first_model.anchors.cpu().numpy())
    post = Postprocess(first_model)
    predictions = {name: [] for name in models}
    correct = {name: 0 for name in models}
    objects = 0
    with torch.inference_mode():
        for start in range(0, len(rows), 4):
            batch = rows[start:start+4]
            images = np.concatenate([mobile.inputs(ctx, row) for row in batch])
            pixels = torch.from_numpy(images).to(device)
            positions, anchor_ids, gt = [], [], []
            for index, row in enumerate(batch):
                boxes, classes = ground_truth(row, annotations[row["id"]])
                chosen, _ = match_anchors(anchors, boxes)
                positions.extend([index] * len(chosen))
                anchor_ids.extend(chosen)
                gt.extend(classes)
            objects += len(gt)
            positions = torch.as_tensor(positions, device=device, dtype=torch.long)
            anchor_ids = torch.as_tensor(anchor_ids, device=device, dtype=torch.long)
            for name, model in models.items():
                values = model(pixels, kernel, lp=True, capture=True)
                logits = values[model.logit_id]
                codes = logits[positions, anchor_ids][:, foreground]
                correct[name] += int(np.count_nonzero(category_ids[codes.argmax(1).cpu().numpy()] == gt))
                for index, (box, logit) in enumerate(zip(values[model.box_id].cpu().numpy(),
                                                         logits.cpu().numpy(), strict=True)):
                    outputs = post(box[None], logit[None])
                    if observe is not None:
                        row = batch[index]
                        observe(name, row, box, logit, outputs, annotations[row["id"]])
                    if verify_delegate and start == 0 and index == 0:
                        check_ctx = context(ctx.threads, paths[name])
                        runtime, counter = mobile.interpreter(check_ctx, "lp")
                        expected = mobile.invoke(runtime, images[index:index+1])
                        if counter.calls() != 47:
                            raise AssertionError("LP delegate did not run all 47 convolutions")
                        for actual, want in zip(outputs, expected, strict=True):
                            np.testing.assert_array_equal(actual, want, err_msg=name)
                    predictions[name].extend(mobile.detections(batch[index], outputs, labels, categories))
            seen = start + len(batch)
            if seen % 256 == 0 or seen == len(rows):
                print(f"Scored {seen}/{len(rows)}", flush=True)
    result = {}
    for name in models:
        metrics = mobile.detection_metrics(truth, ids, predictions[name])
        entry = {"coco_ap": metrics["coco_ap"], "top1": correct[name] / objects}
        if details:
            entry.update({key: metrics[key] for key in ("coco_ap50", "coco_ap75")})
        result[name] = entry
    return {"images": len(rows), "objects": objects, "sample_ids": ids, "results": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dev-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=positive, default=4)
    parser.add_argument("--axis", choices=("weight", "activation"), default="weight")
    parser.add_argument("--factors", nargs="+", type=float, default=(0.80, 0.90, 0.95, 1.05, 1.10, 1.20))
    parser.add_argument("--reference-factor", type=float, default=1.0)
    args = parser.parse_args()
    factors = (args.reference_factor, *args.factors)
    if not all(np.isfinite(x) and x > 0 for x in factors):
        parser.error("Scale factors must be finite and positive")
    if len({f"{x:.2f}" for x in factors}) != len(factors):
        parser.error("Scale factors must have distinct two-decimal labels")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda", torch.cuda.current_device())
    available, capacity = torch.cuda.mem_get_info(device)
    torch.cuda.set_per_process_memory_fraction(min(available, 20 << 30) / capacity, device)
    ctx = context(args.threads)
    model = MobileSSD(args.model)
    models = {"current": model}
    paths = {"current": args.model}
    candidates = {}
    args.output.mkdir(parents=True, exist_ok=False)
    export = export_candidate if args.axis == "weight" else export_activation_candidate
    if args.reference_factor != 1.0:
        paths["current"] = args.output / "reference.tflite"
        models["current"], reference = export(model, args.reference_factor, paths["current"])
    else:
        reference = {"factor": 1.0, "sha256": sha256(args.model)}
    for factor in args.factors:
        name = f"scale_{factor:.2f}"
        paths[name] = args.output / f"{name}.tflite"
        models[name], candidates[name] = export(model, factor, paths[name])
    kernel = make_kernel(ctx, device)
    models = {name: model.to(device).eval() for name, model in models.items()}
    image_ctx, rows = load_rows(ctx, args.dev_run, None)
    identity = json.loads((args.dev_run / "run.json").read_text())
    if len(rows) != 256 or set(identity["train_ids"]).intersection(row["id"] for row in rows):
        raise ValueError("Expected the fixed, disjoint 256-image development split")
    dev = evaluate(image_ctx, rows, models, paths, kernel, device)
    scores = dev["results"]
    best = max(scores, key=lambda name: (scores[name]["coco_ap"], scores[name]["top1"]))
    if best == "current":
        best = max(scores, key=lambda name: (scores[name]["top1"], scores[name]["coco_ap"]))
    print("Development", scores, "selected", best, flush=True)
    result = {
        "layer": depthwise_layer(models["current"]).name,
        "original_weight_scale": depthwise_layer(models["current"]).sw,
        "original_activation_scale": depthwise_layer(models["current"]).sx,
        "axis": args.axis,
        "data": reference,
        "model_sha256": sha256(args.model), "lp_sha256": sha256(ctx.tables / "lp.bin"),
        "candidates": candidates, "dev": dev, "selected_on_dev": best,
    }
    write_json(args.output / "summary.json", result)
    if best != "current":
        result["validation"] = evaluate(ctx, mobile.records(ctx, None), {best: models[best]}, paths,
                                        kernel, device)
        write_json(args.output / "summary.json", result)


if __name__ == "__main__":
    main()

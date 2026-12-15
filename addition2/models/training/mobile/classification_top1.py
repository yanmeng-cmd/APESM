"""Evaluate SSD foreground classification at anchors selected from COCO ground truth."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from drivers import mobilenetv1
from run import sha256, write_json
from training.mobile.diagnose import load_rows
from training.mobile.model import MobileSSD, TensorValue, round_away
from training.mobile.train import context, make_kernel, positive


def corners(boxes):
    center = boxes[:, :2]
    half = boxes[:, 2:] / 2
    return np.concatenate((center - half, center + half), axis=1)


def match_anchors(anchor_corners, ground_truth):
    """Assign each object to its highest-IoU fixed SSD anchor."""
    top_left = np.maximum(ground_truth[:, None, :2], anchor_corners[None, :, :2])
    bottom_right = np.minimum(ground_truth[:, None, 2:], anchor_corners[None, :, 2:])
    intersection = np.maximum(bottom_right - top_left, 0).prod(axis=-1)
    anchor_area = (anchor_corners[:, 2:] - anchor_corners[:, :2]).prod(axis=-1)
    object_area = (ground_truth[:, 2:] - ground_truth[:, :2]).prod(axis=-1)
    iou = intersection / (object_area[:, None] + anchor_area[None, :] - intersection)
    chosen = iou.argmax(axis=1)
    return chosen, iou[np.arange(len(chosen)), chosen]


def ground_truth(image, annotations):
    boxes, categories = [], []
    width, height = image["width"], image["height"]
    for annotation in annotations:
        x, y, w, h = annotation["bbox"]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(width, x + w), min(height, y + h)
        if x1 > x0 and y1 > y0:
            boxes.append((y0 / height, x0 / width, y1 / height, x1 / width))
            categories.append(annotation["category_id"])
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4), categories


def summarize(exact, lp, overlap):
    total = len(exact)
    exact_correct = int(exact.sum())
    lp_correct = int(lp.sum())
    return {
        "objects": total, "baseline_correct": exact_correct, "lp_correct": lp_correct,
        "baseline_top1": exact_correct / total, "lp_top1": lp_correct / total,
        "baseline_minus_lp_points": 100 * (exact_correct - lp_correct) / total,
        "baseline_only_correct": int(np.count_nonzero(exact & ~lp)),
        "lp_only_correct": int(np.count_nonzero(lp & ~exact)),
        "mean_anchor_iou": float(overlap.mean()),
    }


class ClassificationAP:
    """Accumulate one-vs-rest precision-recall from uint8 scores, grouping ties."""

    def __init__(self, categories):
        self.categories = categories
        self.total = np.zeros((len(categories), 256), dtype=np.int64)
        self.positive = np.zeros_like(self.total)
        self.offsets = np.arange(len(categories)) * 256

    def update(self, scores, labels):
        if scores.dtype != np.uint8:
            raise ValueError("Classification AP expects uint8 model scores")
        bins = (scores + self.offsets).ravel()
        self.total += np.bincount(bins, minlength=self.total.size).reshape(self.total.shape)
        classes = np.searchsorted(self.categories, labels)
        if not np.array_equal(self.categories[classes], labels):
            raise ValueError("Ground-truth category missing from the foreground classes")
        np.add.at(self.positive, (classes, scores[np.arange(len(classes)), classes]), 1)

    def summarize(self):
        positive = self.positive[:, ::-1]
        tp = positive.cumsum(axis=1)
        predicted = self.total[:, ::-1].cumsum(axis=1)
        precision = tp / np.maximum(predicted, 1)
        support = tp[:, -1]
        valid = support > 0
        if not valid.any():
            raise ValueError("No foreground labels available for classification AP")
        ap = (precision * positive).sum(axis=1) / np.maximum(support, 1)
        return {
            "classification_map": float(ap[valid].mean()),
            "categories_with_positives": int(valid.sum()),
            "per_category_ap": {int(cat): float(score) for cat, score, n in
                                zip(self.categories, ap, support, strict=True) if n},
        }


class ClassifierHeads:
    """Recompute the six classification branches with supplied feature maps."""

    def __init__(self, model):
        (concat,) = (step for step in model.steps
                     if step[0] == "concat" and step[2] == model.logit_id)
        _, sources, _, self.axis, source_scales, self.target_scale = concat
        reshapes = {step[2]: (step[1], step[3]) for step in model.steps if step[0] == "reshape"}
        layers = {layer.output: layer for layer in model.layers}
        self.parts = []
        for output, scale in zip(sources, source_scales, strict=True):
            source, shape = reshapes[output]
            layer = layers[source]
            if "/ClassPredictor/" not in layer.name:
                raise ValueError("Unexpected operator in the classification heads")
            self.parts.append((layer, shape, scale))
        if len(self.parts) != 6:
            raise ValueError("Expected six classification heads")

    def __call__(self, features, kernel, lp):
        sy, zy = self.target_scale
        results = []
        for layer, shape, (sx, zx) in self.parts:
            feature = features[layer.source]
            code = layer(TensorValue(feature, None), kernel, lp, False).code
            code = code.reshape(len(code), *shape)
            if (sx, zx) != (sy, zy):
                ratio = float(np.float32(sx) * (np.float32(1) / np.float32(sy)))
                offset = float(np.float32(-zx) * np.float32(ratio))
                code = (round_away(code.float() * ratio + offset) + zy).clamp(0, 255).to(torch.uint8)
            results.append(code)
        return torch.cat(results, dim=self.axis)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lp-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=positive, default=4)
    parser.add_argument("--batch", type=positive, default=4)
    parser.add_argument("--limit", type=positive)
    parser.add_argument("--dev-run", type=Path, help="Use the fixed development split saved by training")
    parser.add_argument("--diagnose-heads", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.device == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA not available")
        device = torch.device("cuda", torch.cuda.current_device())
        free, total = torch.cuda.mem_get_info(device)
        torch.cuda.set_per_process_memory_fraction(min(free, 20 << 30) / total, device)
    else:
        device = torch.device("cpu")
    started = monotonic()
    ctx = context(args.threads)
    baseline = MobileSSD(ctx.asset("model")).to(device).eval()
    lp = MobileSSD(args.lp_model).to(device).eval()
    kernel = make_kernel(ctx, device)
    if baseline.classes != lp.classes or baseline.logit_quant != lp.logit_quant:
        raise ValueError("Models must have the same class and logit representation")
    torch.testing.assert_close(baseline.anchors, lp.anchors, rtol=0, atol=0)
    anchor_corners = corners(baseline.anchors.cpu().numpy())
    if args.dev_run:
        ctx, rows = load_rows(ctx, args.dev_run, args.limit)
        dataset = json.loads(ctx.asset("annotations").read_text())
    else:
        dataset = json.loads(ctx.asset("annotations").read_text())
        rows = sorted(dataset["images"], key=lambda row: row["id"])[:args.limit]
    image_ids = [row["id"] for row in rows]
    annotations_by_image = defaultdict(list)
    for annotation in dataset["annotations"]:
        if not annotation["iscrowd"]:
            annotations_by_image[annotation["image_id"]].append(annotation)
    category_ids = np.asarray(sorted(row["id"] for row in dataset["categories"]))
    if len(category_ids) != 80 or category_ids.min() < 1 or category_ids.max() >= baseline.classes:
        raise ValueError("Unexpected COCO foreground class indices")
    matching = {"baseline": [], "lp": []}
    ap = {name: ClassificationAP(category_ids) for name in matching}
    if args.diagnose_heads:
        heads = ClassifierHeads(lp)
        baseline_heads = ClassifierHeads(baseline)
        for (layer, shape, scale), (ref, ref_shape, ref_scale) in zip(
                heads.parts, baseline_heads.parts, strict=True):
            if (layer.name, layer.source, layer.geometry, layer.sx, layer.quant, shape, scale) != (
                    ref.name, ref.source, ref.geometry, ref.sx, ref.quant, ref_shape, ref_scale):
                raise ValueError("Head feature tensors do not match")
        matching.update(exact_features_lp_heads=[], lp_features_exact_head_multiplication=[],
                        exact_features_exact_head_multiplication=[])
    margins = []
    overlap = []
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch):
            batch = rows[start:start + args.batch]
            positions, anchor_ids, labels = [], [], []
            for position, row in enumerate(batch):
                boxes, categories = ground_truth(row, annotations_by_image[row["id"]])
                selected, iou = match_anchors(anchor_corners, boxes)
                positions.extend([position] * len(selected))
                anchor_ids.extend(selected)
                labels.extend(categories)
                overlap.extend(iou)
            if positions:
                positions = torch.as_tensor(positions, device=device, dtype=torch.long)
                anchor_ids = torch.as_tensor(anchor_ids, device=device, dtype=torch.long)
                images = torch.from_numpy(np.concatenate([mobilenetv1.inputs(ctx, row) for row in batch]))
                images = images.to(device)
                baseline_values = baseline(images, kernel, lp=False, capture=True)
                lp_values = lp(images, kernel, lp=True, capture=True)
                logits = {"baseline": baseline_values[baseline.logit_id], "lp": lp_values[lp.logit_id]}
                if args.diagnose_heads:
                    logits.update(
                        exact_features_lp_heads=heads(baseline_values, kernel, True),
                        lp_features_exact_head_multiplication=heads(lp_values, kernel, False),
                        exact_features_exact_head_multiplication=heads(baseline_values, kernel, False),
                    )
                    if start == 0:
                        torch.testing.assert_close(heads(lp_values, kernel, True), logits["lp"], rtol=0, atol=0)
                        torch.testing.assert_close(baseline_heads(baseline_values, kernel, False),
                                                   logits["baseline"], rtol=0, atol=0)
                if start == 0:
                    for name, model in (("baseline", baseline), ("lp", lp)):
                        single = model(images[:1], kernel, lp=(name == "lp"), capture=True)[model.logit_id]
                        torch.testing.assert_close(logits[name][:1], single, rtol=0, atol=0)
                for name, codes in logits.items():
                    scores = codes[positions, anchor_ids].cpu().numpy()[:, category_ids]
                    matching[name].extend(category_ids[scores.argmax(axis=1)] == labels)
                    if name in ap:
                        ap[name].update(scores, labels)
                    if args.diagnose_heads and name == "baseline":
                        truth = np.searchsorted(category_ids, labels)
                        at = np.arange(len(truth))
                        values = scores.astype(np.int16)
                        truth_scores = values[at, truth].copy()
                        values[at, truth] = -1
                        margins.extend(truth_scores - values.max(axis=1))
            seen = start + len(batch)
            if seen % 256 == 0 or seen == len(rows):
                print(f"Measured {seen}/{len(rows)} images", flush=True)

    exact, approx = np.asarray(matching["baseline"]), np.asarray(matching["lp"])
    overlap = np.asarray(overlap)
    if not len(overlap) or exact.shape != approx.shape or exact.shape != overlap.shape:
        raise ValueError("Missing matched classification data")
    good_match = overlap >= 0.5
    metrics = {"all_objects": summarize(exact, approx, overlap)}
    if good_match.any():
        metrics["anchor_iou_at_least_0_5"] = summarize(
            exact[good_match], approx[good_match], overlap[good_match])
    report = {
        "images": len(rows), "sample_ids": image_ids,
        "split": "train2017 development" if args.dev_run else "val2017",
        "matching": "Per non-crowd ground-truth object, use the fixed anchor with maximum IoU.",
        "classification": "Top-1 among 80 foreground classes before prediction-box decoding and NMS.",
        "classification_ap": "Non-interpolated one-vs-rest AP per foreground category on all matched objects, macro-averaged over categories with positives. Equal scores are grouped.",
        "tie_break": "Smallest category id for equal scores, first anchor index for equal IoU.",
        "baseline_model_sha256": sha256(ctx.asset("model")),
        "lp_model_sha256": sha256(args.lp_model), "lp_sha256": sha256(ctx.tables / "lp.bin"),
        "annotation_sha256": sha256(ctx.asset("annotations")),
        "metrics": metrics, "classification_ap_all_objects": {name: ap[name].summarize() for name in ap},
        "elapsed_seconds": monotonic() - started,
    }
    if args.diagnose_heads:
        report["head_diagnosis_top1"] = {name: float(np.mean(values)) for name, values in matching.items()}
        report["head_diagnosis_held_constant"] = "All counterfactual heads use the retained LP model's weights."
        margins = np.asarray(margins)
        report["baseline_correct_margin_codes"] = {
            "wrong_under_lp_median": float(np.median(margins[exact & ~approx])) if (exact & ~approx).any() else None,
            "still_correct_under_lp_median": float(np.median(margins[exact & approx])) if (exact & approx).any() else None,
        }
    write_json(args.output, report)
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()

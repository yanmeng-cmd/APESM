"""COCO training data and SSD targets from the deployed anchors."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


def xyxy(box):
    center, half = box[..., :2], box[..., 2:] / 2
    return torch.cat((center - half, center + half), dim=-1)


def overlaps(anchors, boxes, crowd=False):
    a, b = xyxy(anchors), xyxy(boxes)
    top = torch.maximum(a[:, None, :2], b[:, :2])
    bottom = torch.minimum(a[:, None, 2:], b[:, 2:])
    intersect = (bottom - top).clamp_min(0).prod(-1)
    area = anchors[:, None, 2:].prod(-1)
    union = area if crowd else area + boxes[:, 2:].prod(-1) - intersect
    return intersect / union.clamp_min(1e-8)


def targets(anchors, annotations, scales, classes):
    boxes, labels, crowds = (a.to(anchors.device) for a in annotations)
    flags = torch.zeros(len(anchors), classes, device=anchors.device)
    offsets = torch.zeros_like(anchors)
    positive = torch.zeros(len(anchors), dtype=torch.bool, device=anchors.device)
    if len(boxes):
        similarity = overlaps(anchors, boxes)
        scores, matches = similarity.max(1)
        positive = scores >= 0.5
        # Force each object's best anchor. At a shared anchor choose the best IoU.
        preferred = similarity.argmax(0)
        candidates = torch.arange(len(anchors), device=anchors.device)[:, None] == preferred
        forced_score, forced_match = similarity.masked_fill(~candidates, -1).max(1)
        forced = forced_score >= 0
        matches = torch.where(forced, forced_match, matches)
        positive |= forced
        chosen = boxes[matches[positive]]
        base = anchors[positive]
        flags[positive, labels[matches[positive]]] = 1
        offsets[positive] = torch.cat((
            (chosen[:, :2] - base[:, :2]) / base[:, 2:],
            (chosen[:, 2:] / base[:, 2:]).log(),
        ), dim=1) * anchors.new_tensor(scales)
    valid = torch.ones_like(positive)
    if len(crowds):
        valid = (overlaps(anchors, crowds, crowd=True).amax(1) <= 0.5) | positive
    return flags, offsets, positive, valid


def ssd_loss(boxes, logits, annotations, anchors, scales, classes):
    match = [targets(anchors, sample, scales, classes) for sample in annotations]
    flags, offsets, positive, valid = (torch.stack(group) for group in zip(*match))
    # The checkpoint's SSD configuration uses weighted sigmoid focal loss.
    focal = F.binary_cross_entropy_with_logits(logits, flags, reduction="none")
    p = logits.sigmoid()
    p_t = torch.where(flags > 0, p, 1 - p)
    alpha = torch.where(flags > 0, 0.75, 0.25)
    count = positive.sum().clamp_min(1)
    classification = (focal * (1 - p_t).square() * alpha * valid[..., None]).sum() / count
    localization = F.smooth_l1_loss(boxes[positive], offsets[positive], reduction="sum") / (4 * count)
    return classification, localization


class CocoTraining:
    def __init__(self, root: Path, train_images, dev_images, seed):
        self.root = root
        self.annotations = root / "annotations/instances_train2017.json"
        meta = json.loads(self.annotations.read_text())
        images = {r["id"]: r for r in meta["images"]}
        if len(images) <= dev_images:
            raise ValueError("Development split leaves no training images")
        ids = np.random.default_rng(seed).permutation(sorted(images)).tolist()
        self.dev_ids = ids[:dev_images]
        self.train_ids = ids[dev_images:][:train_images] if train_images else ids[dev_images:]
        self.samples = {i: images[i] for i in self.train_ids}
        self.labels = defaultdict(list)
        for row in meta["annotations"]:
            if row["image_id"] in self.samples and row["bbox"][2] > 0 and row["bbox"][3] > 0:
                self.labels[row["image_id"]].append(row)
        if not (self.root / "train2017").is_dir():
            raise FileNotFoundError(self.root / "train2017")

    def __getitem__(self, image_id):
        record = self.samples[image_id]
        with Image.open(self.root / "train2017" / record["file_name"]) as obj:
            image = np.array(obj.convert("RGB").resize((300, 300), Image.Resampling.BILINEAR))
        boxes, labels, crowds = [], [], []
        iw, ih = record["width"], record["height"]
        for row in self.labels[image_id]:
            x, y, w, h = row["bbox"]
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(iw, x+w), min(ih, y+h)
            if x1 <= x0 or y1 <= y0:
                continue
            box = ((y0+y1)/(2*ih), (x0+x1)/(2*iw), (y1-y0)/ih, (x1-x0)/iw)
            if row.get("iscrowd", 0):
                crowds.append(box)
            else:
                boxes.append(box)
                labels.append(row["category_id"])
        return torch.from_numpy(image), (torch.tensor(boxes).reshape(-1, 4),
                                         torch.tensor(labels, dtype=torch.long),
                                         torch.tensor(crowds).reshape(-1, 4))

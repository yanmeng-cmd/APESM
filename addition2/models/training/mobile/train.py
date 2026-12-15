"""Check, fine-tune and evaluate the COCO SSD-MobileNetV1 deployment model."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from drivers import mobilenetv1
from kernels.lut import build as build_tables
from run import ROOT, Run, sha256, write_json

from .data import CocoTraining, overlaps, ssd_loss
from .kernels import CpuConvolution, GpuConvolution
from .model import MobileSSD


def context(threads, path=None):
    item = next(m for m in json.loads((ROOT / "models.json").read_text())["models"]
                if m["name"] == "MobileNetV1")
    if path is not None:
        item.update({"model": str(path.resolve()), "sha256": sha256(path)})
    ctx = Run(item, ROOT / "build/mobile_train", ROOT / "build/lut", False, threads)
    ctx.build.mkdir(parents=True, exist_ok=True)
    build_tables(ctx.tables)
    return ctx


def make_kernel(ctx, device):
    table = ctx.tables / "lp.bin"
    return GpuConvolution(table, device) if device.type == "cuda" else CpuConvolution(table, ctx.threads)


def check(args, ctx, device):
    model = MobileSSD(ctx.asset("model")).to(device)
    kernel = make_kernel(ctx, device)
    total = 0
    with TemporaryDirectory(dir=ctx.build) as scratch:
        scratch = Path(scratch)
        identity = scratch / "identity.tflite"
        model.export(identity)
        if identity.read_bytes() != model.original:
            raise AssertionError("Initial export does not reproduce the deployment model")
        adapted = replace(ctx, model={**ctx.model, "model": str(identity)})
        for row in mobilenetv1.records(ctx, args.samples):
            image = mobilenetv1.inputs(ctx, row)
            probe = torch.from_numpy(image.copy()).to(device)
            for mode in ("baseline", "lp"):
                path = scratch / "check.trace"
                reference, counter = mobilenetv1.interpreter(ctx, mode, path)
                detections = mobilenetv1.invoke(reference, image)
                with torch.inference_mode():
                    result = model(probe, kernel, lp=mode == "lp", capture=True)
                indices = [layer.output for layer in model.layers]
                expected = mobilenetv1.read_trace(path) if counter else {
                    idx: reference.get_tensor(idx).ravel() for idx in indices}
                if set(expected) != set(indices) or (counter and counter.calls() != len(indices)):
                    raise AssertionError("Incomplete deployment convolution trace")
                for index in indices:
                    np.testing.assert_array_equal(result[index].cpu().numpy().ravel(), expected[index],
                                                  err_msg=f"{mode} tensor {index}")
                for index in (model.box_id, model.logit_id):
                    np.testing.assert_array_equal(result[index].cpu().numpy(), reference.get_tensor(index),
                                                  err_msg=f"{mode} detector tensor {index}")
                exported, _ = mobilenetv1.interpreter(adapted, mode)
                for actual, want in zip(mobilenetv1.invoke(exported, image), detections):
                    np.testing.assert_array_equal(actual, want)
                total += len(indices)
    print(json.dumps({"status": "pass", "device": str(device), "samples": args.samples,
                      "verified_convolution_outputs": total, "initial_export_byte_identical": True}))


def save_checkpoint(path, data):
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    temp.replace(path)


def ranking_distillation(logits, target):
    logits, target = logits[..., 1:], target[..., 1:]
    student_peak, student_class = logits.max(dim=-1)
    teacher_peak, teacher_class = target.max(dim=-1)
    anchors = torch.cat((teacher_peak.topk(64, dim=1).indices,
                         student_peak.detach().topk(64, dim=1).indices), dim=1)
    idx = anchors.unsqueeze(-1).expand(-1, -1, logits.size(-1))
    logits, target = logits.gather(1, idx), target.gather(1, idx)
    classes = torch.stack((teacher_class.gather(1, anchors),
                           student_class.gather(1, anchors)), dim=-1)
    confidence = F.smooth_l1_loss(logits.gather(2, classes), target.gather(2, classes))
    ordering = F.kl_div(F.log_softmax(student_peak.gather(1, anchors), dim=1),
                        F.softmax(teacher_peak.gather(1, anchors), dim=1),
                        reduction="batchmean")
    return confidence + ordering


def box_distillation(predicted, expected, anchors, scales):
    def corners(box):
        center = anchors[..., :2] + (box[..., :2] / box.new_tensor(scales[:2])) * anchors[..., 2:]
        extent = (box[..., 2:] / box.new_tensor(scales[2:])).exp() * anchors[..., 2:] / 2
        return center - extent, center + extent

    a0, a1 = corners(predicted)
    b0, b1 = corners(expected)
    intersect = (torch.minimum(a1,b1) - torch.maximum(a0,b0)).clamp_min(0).prod(-1)
    union = (a1-a0).prod(-1) + (b1-b0).prod(-1) - intersect
    return F.smooth_l1_loss(predicted, expected) + (1 - intersect / union.clamp_min(1e-9)).mean()


def detector_distillation(teacher, boxes, logits, targets, branch):
    with torch.no_grad():
        scale, zero = teacher.logit_quant
        logit_target = (targets[teacher.logit_id].float() - zero) * scale
    if branch == "scores":
        return ranking_distillation(logits, logit_target)
    with torch.no_grad():
        scale, zero = teacher.box_quant
        box_target = (targets[teacher.box_id].float() - zero) * scale
        # The strongest foreground anchors dominate the detector's final ranking.
        anchors = logit_target[..., 1:].amax(dim=-1).topk(48, dim=1).indices.unsqueeze(-1)
        classes = anchors.expand(-1, -1, logits.size(-1))
        coords = anchors.expand(-1, -1, boxes.size(-1))
    if branch == "boxes":
        return box_distillation(boxes.gather(1, coords), box_target.gather(1, coords),
                                teacher.anchors[anchors.squeeze(-1)], teacher.scales)
    cls = F.smooth_l1_loss(logits.gather(1, classes), logit_target.gather(1, classes))
    loc = F.smooth_l1_loss(boxes.gather(1, coords), box_target.gather(1, coords))
    return cls + loc


def feature_distillation(layers, features, targets):
    losses = []
    for layer, predicted in zip(layers, features, strict=True):
        target = (targets[layer.output].float() - layer.zo) * layer.sy
        # Normalize by feature energy so the strongest tap does not set the
        # weight of the feature loss for every other tap.
        normalizer = target.square().mean().clamp_min(0.25)
        losses.append(F.smooth_l1_loss(predicted, target, beta=0.25) / normalizer)
    return torch.stack(losses).mean()


def matched_classification_loss(logits, labels, anchors, foreground, teacher_logits=None):
    """Supervise the same highest-IoU fixed anchor used by foreground Top-1."""
    scores, categories, teacher_scores = [], [], []
    for index, (boxes, classes, _) in enumerate(labels):
        if len(boxes):
            anchor_ids = overlaps(anchors, boxes.to(anchors.device)).argmax(dim=0)
            scores.append(logits[index, anchor_ids, :][:, foreground])
            categories.append(torch.searchsorted(foreground, classes.to(anchors.device)))
            if teacher_logits is not None:
                teacher_scores.append(teacher_logits[index, anchor_ids, :][:, foreground])
    if not scores:
        zero = logits.sum() * 0
        return zero, zero if teacher_logits is not None else None
    scores = torch.cat(scores)
    supervised = F.cross_entropy(scores, torch.cat(categories))
    distill = None
    if teacher_scores:
        distill = F.kl_div(scores.log_softmax(dim=-1), torch.cat(teacher_scores).softmax(dim=-1),
                           reduction="batchmean")
    return supervised, distill


def train(args, ctx, device):
    if not args.smoke and device.type != "cuda":
        raise ValueError("Use --device cuda for real training")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = MobileSSD(ctx.asset("model")).to(device)
    kernel = make_kernel(ctx, device)
    teacher = MobileSSD(args.teacher).to(device) if args.teacher else None
    feature_taps = []
    paired_heads = None
    if args.feature_only:
        upstream = [layer for layer in model.layers if layer.name.startswith("FeatureExtractor/")]
        sources = {layer.source for layer in model.layers if "/ClassPredictor/" in layer.name}
        feature_taps = [layer for layer in upstream if layer.output in sources]
        if len(upstream) != 35 or len(feature_taps) != 6:
            raise ValueError("Expected 35 feature convolutions supplying six SSD classification inputs")
        for layer in model.layers:
            layer.requires_grad_(False)
        for layer in upstream:
            layer.weight.requires_grad_(True)
            layer.gate_lp_clipping = args.gate_lp_clipping
        original_codes = [layer.quantized_weights() for layer in model.layers]
        # Break synchronized rounding transitions without changing the starting integer model.
        with torch.no_grad():
            for layer, (weight, _) in zip(model.layers, original_codes, strict=True):
                if layer.weight.requires_grad:
                    layer.weight.add_((torch.rand_like(layer.weight) - 0.5) * (0.9 * layer.sw))
                    torch.testing.assert_close(layer.quantized_weights()[0], weight, rtol=0, atol=0)
        foreground = torch.tensor(
            [i for i, label in enumerate(ctx.asset("labels").read_text().splitlines()) if i and label != "???"],
            device=device, dtype=torch.long,
        )
        if len(foreground) != 80 or int(foreground[-1]) >= model.classes:
            raise ValueError("Expected 80 COCO foreground classes")
        if args.paired_head_weight:
            from .classification_top1 import ClassifierHeads
            paired_heads = ClassifierHeads(model)
            exact_layers = {layer.output: layer for layer in teacher.layers}
            for layer in feature_taps:
                ref = exact_layers[layer.output]
                if (layer.name, layer.sy, layer.zo, layer.geometry) != (
                        ref.name, ref.sy, ref.zo, ref.geometry):
                    raise ValueError("Exact and LP classifier input representations differ")
            torch.testing.assert_close(model.anchors, teacher.anchors, rtol=0, atol=0)
    elif args.head_only:
        heads = {layer for layer in model.layers if layer.name.startswith("BoxPredictor_")}
        if len(heads) != 12:
            raise ValueError("Expected six classification and six regression heads")
        if args.branch != "both":
            token = "/ClassPredictor/" if args.branch == "scores" else "/BoxEncodingPredictor/"
            heads = {layer for layer in heads if token in layer.name}
            if len(heads) != 6:
                raise ValueError(f"Expected six {args.branch} prediction heads")
        unfrozen = set(heads)
        for block in args.feature_blocks:
            depthwise = [layer for layer in model.layers if f"/Conv2d_{block}_depthwise/" in layer.name]
            pointwise = [layer for layer in model.layers if f"/Conv2d_{block}_pointwise/" in layer.name]
            if len(depthwise) != 1 or len(pointwise) != 1:
                raise ValueError(f"Expected one depthwise and pointwise convolution for block {block}")
            unfrozen.update((*depthwise, *pointwise))
            feature_taps.append(pointwise[0])
        for layer in model.layers:
            layer.requires_grad_(layer in unfrozen)
    feature_outputs = tuple(layer.output for layer in feature_taps)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if args.feature_only:
        # Express learning rate in integer weight-code units for each layer.
        parameters = [{"params": [layer.weight], "lr": args.lr * layer.sw} for layer in upstream]
        optimizer = torch.optim.AdamW(parameters, weight_decay=0)
    else:
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=4e-5)
    data = None if args.smoke else CocoTraining(args.data, args.train_images, args.dev_images, args.seed)
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "progress.pt"
    if path.exists() != args.resume:
        raise ValueError("Use an empty output or pass --resume with an existing progress.pt")
    identity = {
        "training": "synthetic_smoke" if args.smoke else "coco_train2017",
        "front_multiplier": args.forward, "device": str(device), "seed": args.seed,
        "train_scope": ("features" if args.feature_only else args.branch if args.branch != "both"
                        else ("heads" if args.head_only else "all")),
        "feature_blocks": list(args.feature_blocks),
        "feature_weight": args.feature_weight,
        "trainable_layers": [c.name for c in model.layers if c.weight.requires_grad],
        "teacher_sha256": sha256(args.teacher) if args.teacher else None,
        "teacher_weight": args.teacher_weight,
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "code": {
            str(file.relative_to(ROOT)): sha256(file)
            for file in sorted(Path(__file__).resolve().parent.glob("*.py")) +
                        [ROOT / "kernels/apesm.h", ROOT / "kernels/tflite/adapter.cpp"]
        },
        "batch": args.batch, "lr": args.lr, "model_sha256": sha256(ctx.asset("model")),
        "lp_sha256": sha256(ctx.tables / "lp.bin"),
        "annotations_sha256": sha256(data.annotations) if data else None,
        "train_ids": data.train_ids if data else [], "dev_ids": data.dev_ids if data else [],
        "dataset_root": str(data.root.resolve()) if data else None,
    }
    if args.feature_only:
        identity.update(lr_units="weight_codes", top1_weight=args.top1_weight,
                        feature_tensors=list(feature_outputs), max_initial_offset_codes=0.45)
    if args.gate_lp_clipping:
        identity["gate_lp_clipping"] = True
    if paired_heads is not None:
        identity.update(paired_head_weight=args.paired_head_weight,
                        paired_head_target="exact features through the same frozen LP classification heads")
    start = 0
    if args.resume:
        state = torch.load(path, map_location=device, weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Resume settings differ from the existing checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
    write_json(folder / "run.json", identity)
    if args.smoke:
        pixels = torch.randint(0, 256, (args.batch, 300, 300, 3), dtype=torch.uint8, device=device)
        labels = [(model.anchors[900:901].detach(), torch.tensor([1]), torch.empty(0, 4))] * args.batch
    times = []
    previous = trainable[-1].detach().clone() if args.smoke else None
    for step in range(start + 1, args.steps + 1):
        begin = monotonic()
        if data:
            first = (step - 1) * args.batch
            ids = [data.train_ids[i % len(data.train_ids)] for i in range(first, first + args.batch)]
            imgs, labels = zip(*(data[i] for i in ids))
            pixels = torch.stack(imgs).to(device)
        optimizer.zero_grad(set_to_none=True)
        boxes, logits, *features = model(pixels, kernel, lp=args.forward == "lp",
                                          feature_outputs=feature_outputs)
        cls, loc = ssd_loss(boxes, logits, labels, model.anchors, model.scales, model.classes)
        supervised = cls if args.branch == "scores" else loc if args.branch == "boxes" else cls + loc
        distill = feature_loss = top1_loss = paired_loss = paired_logits = None
        loss = supervised
        if teacher:
            with torch.no_grad():
                targets = teacher(pixels, kernel, lp=False, capture=True)
                if paired_heads is not None:
                    scale, zero = model.logit_quant
                    paired_logits = (paired_heads(targets, kernel, True).float() - zero) * scale
        if args.feature_only:
            top1_loss, paired_loss = matched_classification_loss(
                logits, labels, model.anchors, foreground, paired_logits)
            loss = loss + args.top1_weight * top1_loss
            if paired_loss is not None:
                loss = loss + args.paired_head_weight * paired_loss
        if teacher:
            if args.teacher_weight or not args.feature_only:
                distill = detector_distillation(teacher, boxes, logits, targets, args.branch)
                loss = loss + args.teacher_weight * distill
            if feature_taps and (paired_heads is None or args.feature_weight):
                feature_loss = feature_distillation(feature_taps, features[0], targets)
                loss = loss + args.feature_weight * feature_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite training loss at step {step}")
        loss.backward()
        if args.feature_only:
            # Clip per layer so a large gradient in one layer cannot shrink all others.
            grad = torch.stack([torch.nn.utils.clip_grad_norm_([weight], 1, error_if_nonfinite=True)
                                for weight in trainable]).amax()
        else:
            grad = torch.nn.utils.clip_grad_norm_(trainable, 10, error_if_nonfinite=True)
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = monotonic() - begin
        times.append(elapsed)
        print(json.dumps({"step": step, "classification": cls.item(), "localization": loc.item(),
                          "distillation": distill.item() if distill is not None else None,
                          "feature_distillation": feature_loss.item() if feature_loss is not None else None,
                          "matched_classification": top1_loss.item() if top1_loss is not None else None,
                          "paired_head_distillation": paired_loss.item() if paired_loss is not None else None,
                          "loss": loss.item(), "grad_norm": grad.item(), "seconds": elapsed}), flush=True)
        if step % args.save_every == 0 or step == args.steps:
            save_checkpoint(path, {"identity": identity, "step": step, "model": model.state_dict(),
                                   "optimizer": optimizer.state_dict()})
    if args.smoke and times and torch.equal(previous, trainable[-1]):
        raise AssertionError("Smoke training failed to update a trainable weight tensor")
    export = folder / "trained.tflite"
    temp = export.with_suffix(".tmp")
    model.export(temp)
    temp.replace(export)
    report = {"status": "pass", "completed_steps": max(start, args.steps),
              "new_steps": len(times), "median_step_seconds": median(times[1:] or times) if times else None,
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
              "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
              "export_sha256": sha256(export), "different_export": sha256(export) != identity["model_sha256"]}
    if args.smoke and not report["different_export"]:
        raise AssertionError("Smoke training did not change the deployable model")
    if args.feature_only:
        changed = {}
        for layer, (initial_weight, initial_bias) in zip(model.layers, original_codes, strict=True):
            weight, bias = layer.quantized_weights()
            torch.testing.assert_close(bias, initial_bias, rtol=0, atol=0)
            count = int(torch.count_nonzero(weight != initial_weight))
            if layer.weight.requires_grad:
                changed[layer.name] = count
            elif count:
                raise AssertionError(f"Frozen layer changed: {layer.name}")
        report.update(changed_feature_weight_codes=sum(changed.values()), changed_by_layer=changed,
                      total_feature_weight_codes=sum(layer.weight.numel() for layer in upstream),
                      frozen_heads_and_biases_verified=True)
    write_json(folder / "training.json", report)
    print(json.dumps(report), flush=True)


def evaluate(args, ctx):
    if args.model:
        ctx = context(ctx.threads, args.model)
    if args.dev_run:
        selection = json.loads((args.dev_run / "run.json").read_text())
        if not selection["dev_ids"]:
            raise ValueError("No development images recorded in this run")
        root = Path(selection["dataset_root"])
        ann = root / "annotations/instances_train2017.json"
        if sha256(ann) != selection["annotations_sha256"]:
            raise ValueError("Development annotation checksum changed")
        ctx = replace(ctx, model={**ctx.model, "annotations": str(ann), "dataset": str(root / "train2017")})
        wanted = set(selection["dev_ids"])
        rows = [row for row in mobilenetv1.records(ctx, None) if row["id"] in wanted]
    else:
        rows = mobilenetv1.records(ctx, ctx.model["samples"])
    if args.limit is not None:
        if args.sample_seed is None:
            rows = rows[:args.limit]
        else:
            count = min(args.limit, len(rows))
            indices = np.random.default_rng(args.sample_seed).choice(len(rows), count, replace=False)
            rows = [rows[i] for i in sorted(indices)]
    elapsed = monotonic()
    result = mobilenetv1.evaluate_records(ctx, args.mode, rows)
    record = {"mode": args.mode, "model_sha256": sha256(ctx.asset("model")),
              "lp_sha256": sha256(ctx.tables / "lp.bin") if args.mode == "lp" else None,
              "annotations_sha256": sha256(ctx.asset("annotations")),
              "split": "development" if args.dev_run else "val2017",
              "sample_seed": args.sample_seed,
              "seconds": monotonic() - elapsed, **result}
    if args.output:
        write_json(args.output, record)
    print(json.dumps(record), flush=True)


def positive(value):
    integer = int(value)
    if integer < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return integer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=positive, default=4)
    parser.add_argument("--gpu-memory-gib", type=positive, default=20)
    commands = parser.add_subparsers(dest="action", required=True)
    verify = commands.add_parser("check")
    verify.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    verify.add_argument("--samples", type=positive, default=1)
    verify.add_argument("--model", type=Path)
    training = commands.add_parser("train")
    training.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    training.add_argument("--data", type=Path, default=ROOT / "assets/datasets/coco2017")
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--steps", type=positive, required=True)
    training.add_argument("--batch", type=positive, default=1)
    training.add_argument("--lr", type=float, default=3e-4)
    training.add_argument("--train-images", type=positive)
    training.add_argument("--dev-images", type=positive, default=256)
    training.add_argument("--seed", type=int, default=2026)
    training.add_argument("--save-every", type=positive, default=50)
    training.add_argument("--forward", choices=("exact", "lp"), default="lp")
    training.add_argument("--initial-model", type=Path)
    scopes = training.add_mutually_exclusive_group()
    scopes.add_argument("--head-only", action="store_true")
    scopes.add_argument("--feature-only", action="store_true",
                        help="Update upstream weights only, with --lr measured in weight-code units")
    training.add_argument("--top1-weight", type=float, default=1.0,
                          help="Weight of matched-anchor classification loss in --feature-only mode")
    training.add_argument("--paired-head-weight", type=float, default=0.0,
                          help="Distill scores from exact inputs through frozen LP heads")
    training.add_argument("--gate-lp-clipping", action="store_true",
                          help="Suppress feature gradients where actual LP requantization clips")
    training.add_argument("--branch", choices=("both","scores","boxes"), default="both")
    training.add_argument("--teacher", type=Path)
    training.add_argument("--teacher-weight", type=float, default=0.5)
    training.add_argument("--feature-blocks", nargs="+", type=int, choices=range(1, 14), default=())
    training.add_argument("--feature-weight", type=float, default=1.0)
    training.add_argument("--smoke", action="store_true")
    training.add_argument("--resume", action="store_true")
    testing = commands.add_parser("eval")
    testing.add_argument("--model", type=Path)
    testing.add_argument("--mode", choices=("baseline", "lp"), required=True)
    testing.add_argument("--limit", type=positive)
    testing.add_argument("--sample-seed", type=int)
    testing.add_argument("--dev-run", type=Path)
    testing.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.action == "eval":
        evaluate(args, context(args.threads))
        return
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA PyTorch and an available GPU are required")
        device = torch.device("cuda", torch.cuda.current_device())
        available, total = torch.cuda.mem_get_info(device)
        budget = min(args.gpu_memory_gib << 30, available)
        torch.cuda.set_per_process_memory_fraction(budget / total, device)
    ctx = context(args.threads, args.model if args.action == "check" else args.initial_model)
    if args.action == "check":
        check(args, ctx, device)
    else:
        if not np.isfinite(args.lr) or args.lr <= 0:
            parser.error("--lr must be positive and finite")
        if not np.isfinite(args.teacher_weight) or args.teacher_weight < 0:
            parser.error("--teacher-weight must be nonnegative and finite")
        if args.branch != "both" and (not args.head_only or not args.teacher):
            parser.error("Branch distillation requires --head-only and --teacher")
        if args.feature_blocks and (not args.head_only or not args.teacher or args.branch != "both"):
            parser.error("Feature distillation requires --head-only, --teacher and --branch both")
        if args.feature_only and (not args.teacher or args.branch != "both"):
            parser.error("--feature-only requires --teacher and --branch both")
        if not np.isfinite(args.top1_weight) or args.top1_weight < 0:
            parser.error("--top1-weight must be nonnegative and finite")
        if not np.isfinite(args.paired_head_weight) or args.paired_head_weight < 0:
            parser.error("--paired-head-weight must be nonnegative and finite")
        if args.paired_head_weight and (not args.feature_only or args.forward != "lp"):
            parser.error("--paired-head-weight requires --feature-only with an LP forward")
        if args.gate_lp_clipping and (not args.feature_only or args.forward != "lp" or
                                     device.type != "cuda"):
            parser.error("--gate-lp-clipping requires CUDA, --feature-only and an LP forward")
        if len(set(args.feature_blocks)) != len(args.feature_blocks):
            parser.error("--feature-blocks must be unique")
        if not np.isfinite(args.feature_weight) or args.feature_weight < 0:
            parser.error("--feature-weight must be nonnegative and finite")
        train(args, ctx, device)


if __name__ == "__main__":
    main()

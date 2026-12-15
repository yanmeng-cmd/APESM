"""Measure how SSD class scores and box regression affect LP detection AP."""
import argparse
from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import struct
from time import monotonic

from ai_edge_litert.interpreter import Interpreter, OpResolverType
import numpy as np
from pycocotools.coco import COCO
import tflite
import torch

from drivers import mobilenetv1
from run import sha256, write_json

from .model import MobileSSD
from .train import context, make_kernel, positive


class Postprocess:
    """Run the checked model's final Logistic and Detection_PostProcess ops."""

    def __init__(self, model, *, preserve_intermediates=False):
        graph = model.flat.Subgraphs(0)
        count = graph.OperatorsLength()
        scores, detect = (graph.Operators(i) for i in (count - 2, count - 1))
        scores_op = model.flat.OperatorCodes(scores.OpcodeIndex())
        detect_op = model.flat.OperatorCodes(detect.OpcodeIndex())
        if (scores_op.BuiltinCode() != tflite.BuiltinOperator.LOGISTIC or
                detect_op.CustomCode() != b"TFLite_Detection_PostProcess" or
                scores.Inputs(0) != model.logit_id or detect.Inputs(0) != model.box_id or
                detect.Inputs(1) != scores.Outputs(0)):
            raise ValueError("Unexpected SSD postprocessing graph")
        raw = bytearray(model.original)
        # Keep the original operators, output tensors and anchor buffer. Point
        # the original operator vector at the final two operator tables.
        table = graph._tab
        operators = table.Vector(table.Offset(10))
        struct.pack_into("<I", raw, operators - 4, 2)
        for i, op in enumerate((scores, detect)):
            slot = operators + 4 * i
            struct.pack_into("<I", raw, slot, op._tab.Pos - slot)
        # Append the new input vector of scalar tensor indices.
        raw.extend(bytes(-len(raw) % 4))
        start = len(raw)
        raw.extend(struct.pack("<Iii", 2, model.box_id, model.logit_id))
        slot = table.Pos + table.Offset(6)
        struct.pack_into("<I", raw, slot, start - slot)
        self.runtime = Interpreter(
            model_content=bytes(raw), num_threads=1,
            experimental_op_resolver_type=OpResolverType.BUILTIN_REF,
            experimental_preserve_all_tensors=preserve_intermediates,
        )
        self.runtime.allocate_tensors()
        self.inputs = [item["index"] for item in self.runtime.get_input_details()]
        self.outputs = [item["index"] for item in self.runtime.get_output_details()]
        if self.inputs != [model.box_id, model.logit_id]:
            raise ValueError("Unexpected SSD postprocessing inputs")

    def __call__(self, boxes, logits):
        for index, value in zip(self.inputs, (boxes, logits)):
            self.runtime.set_tensor(index, value)
        self.runtime.invoke()
        return [self.runtime.get_tensor(index) for index in self.outputs]


def load_rows(ctx, manifest, limit):
    if manifest:
        data = json.loads((manifest / "run.json").read_text())
        root = Path(data["dataset_root"])
        ann = root / "annotations/instances_train2017.json"
        if sha256(ann) != data["annotations_sha256"]:
            raise ValueError("Development annotations changed")
        wanted = set(data["dev_ids"])
        ctx = replace(ctx, model={**ctx.model, "annotations": str(ann), "dataset": str(root / "train2017")})
        rows = [r for r in mobilenetv1.records(ctx, None) if r["id"] in wanted]
        if len(rows) != len(wanted):
            raise ValueError("Could not recover every development sample")
    else:
        rows = mobilenetv1.records(ctx, ctx.model["samples"])
    return ctx, rows[:limit]


def head_outputs(model, kernel, image, lp):
    captured = model(image, kernel, lp=lp, capture=True)
    return tuple(captured[i].cpu().numpy() for i in (model.box_id, model.logit_id))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dev-run", type=Path)
    parser.add_argument("--limit", type=positive)
    parser.add_argument("--threads", type=positive, default=4)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--lp-only", action="store_true")
    mode_group.add_argument("--standard", action="store_true",
                            help="Evaluate exact and LP without swapping detector outputs")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.device == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA not available")
        device = torch.device("cuda", torch.cuda.current_device())
        available, total = torch.cuda.mem_get_info(device)
        torch.cuda.set_per_process_memory_fraction(min(available, 20 << 30) / total, device)
    else:
        device = torch.device("cpu")
    exact_ctx = context(args.threads)
    lp_ctx = context(args.threads, args.model)
    image_ctx, rows = load_rows(exact_ctx, args.dev_run, args.limit)
    kernel = make_kernel(exact_ctx, device)
    teacher = None if args.lp_only else MobileSSD(exact_ctx.asset("model")).to(device)
    student = MobileSSD(args.model).to(device)
    postprocess = Postprocess(student)
    if teacher and (teacher.box_quant, teacher.logit_quant) != (student.box_quant, student.logit_quant):
        raise ValueError("Teacher and student detection tensors have different quantization")
    checks = {"lp": mobilenetv1.interpreter(lp_ctx, "lp")[0]}
    if teacher:
        checks["exact"] = mobilenetv1.interpreter(exact_ctx, "baseline")[0]
    with redirect_stdout(io.StringIO()):
        truth = COCO(str(image_ctx.asset("annotations")))
    labels = image_ctx.asset("labels").read_text().splitlines()
    categories = set(truth.getCatIds())
    found = {name: [] for name in checks}
    if teacher and not args.standard:
        found.update(exact_scores_lp_boxes=[], lp_scores_exact_boxes=[])
    start = monotonic()
    with torch.inference_mode():
        for i, row in enumerate(rows):
            rgb = mobilenetv1.inputs(image_ctx, row)
            image = torch.from_numpy(rgb.copy()).to(device)
            lp_box, lp_logit = head_outputs(student, kernel, image, True)
            outcomes = {"lp": postprocess(lp_box, lp_logit)}
            if teacher:
                exact_box, exact_logit = head_outputs(teacher, kernel, image, False)
                outcomes["exact"] = postprocess(exact_box, exact_logit)
                if not args.standard:
                    outcomes.update(exact_scores_lp_boxes=postprocess(lp_box, exact_logit),
                                    lp_scores_exact_boxes=postprocess(exact_box, lp_logit))
            if i < 2:
                for mode, reference in checks.items():
                    for actual, expected in zip(outcomes[mode], mobilenetv1.invoke(reference, rgb)):
                        np.testing.assert_array_equal(actual, expected, err_msg=mode)
            for mode, prediction in outcomes.items():
                found[mode].extend(mobilenetv1.detections(row, prediction, labels, categories))
            if (i + 1) % 100 == 0:
                print(f"Scored {i+1}/{len(rows)} images", flush=True)
    ids = [row["id"] for row in rows]
    result = {"samples": len(rows), "sample_ids": ids,
              "split": "development" if args.dev_run else "val2017",
              "elapsed_seconds": monotonic() - start, "model_sha256": sha256(args.model),
              "lp_sha256": sha256(lp_ctx.tables / "lp.bin"),
              "tflite_parity_samples": min(2, len(rows)), "results": {
                  mode: mobilenetv1.detection_metrics(truth, ids, arr) for mode, arr in found.items()
              }}
    if args.output:
        write_json(args.output, result)
    print(json.dumps({k: v for k,v in result.items() if k != "sample_ids"}), flush=True)


if __name__ == "__main__":
    main()

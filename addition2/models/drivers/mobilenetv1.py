"""TFLite SSD-MobileNetV1 with a native delegate for its 47 UINT8 convolutions."""
from contextlib import redirect_stdout
import io
import json
import struct

from ai_edge_litert.interpreter import Interpreter, OpResolverType, load_delegate
import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import tflite

from kernels.native import Counter, library


def records(ctx, limit):
    images = json.loads(ctx.asset("annotations").read_text())["images"]
    return sorted(images, key=lambda item: item["id"])[:limit]


def inputs(ctx, item):
    with Image.open(ctx.asset("dataset") / item["file_name"]) as image:
        resized = image.convert("RGB").resize((300, 300), Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.uint8)[None]


def target_ids(path, expected=47):
    model = tflite.Model.GetRootAsModel(path.read_bytes(), 0)
    graph = model.Subgraphs(0)
    outputs = []
    for idx in range(graph.OperatorsLength()):
        node = graph.Operators(idx)
        op = model.OperatorCodes(node.OpcodeIndex()).BuiltinCode()
        if op in (tflite.BuiltinOperator.CONV_2D, tflite.BuiltinOperator.DEPTHWISE_CONV_2D):
            outputs.append(node.Outputs(0))
    if len(outputs) != expected:
        raise ValueError(f"Expected {expected} MobileNetV1 convolutions, found {len(outputs)}")
    return outputs


def interpreter(ctx, mode, trace=None):
    delegates = []
    counter = None
    if mode != "baseline":
        path = library("tflite")
        counter = Counter(path)
        delegates.append(load_delegate(str(path), {
            "table": ctx.table(mode), "threads": ctx.threads,
            "trace": str(trace) if trace else "",
        }))
    runtime = Interpreter(
        model_path=str(ctx.asset("model")), num_threads=ctx.threads,
        experimental_op_resolver_type=OpResolverType.BUILTIN_REF,
        experimental_preserve_all_tensors=trace is not None,
        experimental_delegates=delegates,
    )
    runtime.allocate_tensors()
    return runtime, counter


def invoke(runtime, image):
    runtime.set_tensor(runtime.get_input_details()[0]["index"], image)
    runtime.invoke()
    return [runtime.get_tensor(out["index"]) for out in runtime.get_output_details()]


def read_trace(path):
    tensors = {}
    with path.open("rb") as stream:
        while header := stream.read(8):
            index, size = struct.unpack("=II", header)
            data = stream.read(size)
            if len(data) != size or index in tensors:
                raise ValueError("Invalid delegate tensor trace")
            tensors[index] = np.frombuffer(data, dtype=np.uint8)
    return tensors


def check_exact(ctx, image, expected=47):
    trace = ctx.build / "exact.trace"
    native, _ = interpreter(ctx, "baseline", trace)
    native_output = invoke(native, image)
    wanted = {i: native.get_tensor(i).view(np.uint8).ravel()
              for i in target_ids(ctx.asset("model"), expected)}
    del native
    adapted, counter = interpreter(ctx, "exact", trace)
    output = invoke(adapted, image)
    got = read_trace(trace)
    if set(wanted) != set(got) or counter.calls() != len(wanted):
        raise AssertionError(f"TFLite convolution trace incomplete: {len(got)} vs {len(wanted)}")
    for index in wanted:
        if not np.array_equal(wanted[index], got[index]):
            where = int(np.flatnonzero(wanted[index] != got[index])[0])
            raise AssertionError(f"TFLite tensor {index} at {where}: {wanted[index][where]} != {got[index][where]}")
    for a, b in zip(native_output, output):
        np.testing.assert_array_equal(a, b)
    trace.unlink()
    return counter.calls(), counter.multiplies()


def exact(ctx):
    item = records(ctx, 1)[0]
    calls, multiplies = check_exact(ctx, inputs(ctx, item))
    return {"status": "pass", "samples": 1, "checked_convolution_nodes": calls,
            "sample_selection": {"coco_ids": [item["id"]]},
            "checked_multiplications": multiplies}


def evaluate(ctx, mode):
    rows = records(ctx, 1 if ctx.smoke else ctx.model["samples"])
    return evaluate_records(ctx, mode, rows)


def detections(item, output, labels, categories):
    boxes, classes, scores, number = output
    for i in range(min(int(number[0]), len(scores[0]))):
        category = int(classes[0, i]) + 1
        if category not in categories or category >= len(labels) or labels[category] == "???":
            continue
        y0, x0, y1, x1 = boxes[0, i]
        yield {"image_id": item["id"], "category_id": category,
               "bbox": [float(x0*item["width"]), float(y0*item["height"]),
                        float((x1-x0)*item["width"]), float((y1-y0)*item["height"])],
               "score": float(scores[0, i])}


def detection_metrics(truth, ids, found):
    ap = ap50 = ap75 = 0.0
    if found:
        with redirect_stdout(io.StringIO()):
            predicted = truth.loadRes(found)
            evaluation = COCOeval(truth, predicted, "bbox")
            evaluation.params.imgIds = ids
            evaluation.evaluate()
            evaluation.accumulate()
            evaluation.summarize()
        ap, ap50, ap75 = map(float, evaluation.stats[:3])
    return {"coco_ap": ap, "coco_ap50": ap50, "coco_ap75": ap75, "detections": len(found)}


def evaluate_records(ctx, mode, rows):
    runtime, counter = interpreter(ctx, mode)
    labels = ctx.asset("labels").read_text().splitlines()
    with redirect_stdout(io.StringIO()):
        truth = COCO(str(ctx.asset("annotations")))
    categories = set(truth.getCatIds())
    ids = [item["id"] for item in rows]
    found = []
    for item in rows:
        found.extend(detections(item, invoke(runtime, inputs(ctx, item)), labels, categories))
    metrics = detection_metrics(truth, ids, found)
    count = counter.calls() if counter else 0
    if counter and count != 47 * len(rows):
        raise AssertionError(f"Expected 47 APESM convolutions per image, got {count} calls")
    multiplies = counter.multiplies() if counter else 0
    return {"samples": len(rows), **metrics, "convolution_calls": count,
            "sample_selection": {"coco_ids": ids},
            "replaced_multiplications": multiplies,
            "target_multiplications": multiplies if counter else None}

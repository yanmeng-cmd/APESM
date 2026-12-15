"""Bind supported ONNX nodes to the project's native kernels."""
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper

from kernels.native import Counter, library

OPS = {"QLinearConv": "QConvU8", "MatMulInteger": "MatMulU8"}


def derive(ctx, op, expected, mode, trace):
    model = onnx.load(ctx.asset("model"), load_external_data=False)
    graph = model.graph
    names = [node.output[0] for node in graph.node if not node.domain and node.op_type == op]
    if len(names) != expected:
        raise ValueError(f"Expected {expected} {op}, found {len(names)}")
    if trace:
        model = onnx.shape_inference.infer_shapes(model)
        graph = model.graph
        value_info = {value.name: value for value in graph.value_info}
        dtype, rank = ((onnx.TensorProto.UINT8, 4) if op == "QLinearConv"
                       else (onnx.TensorProto.INT32, 3))
        graph.output.extend(value_info[name] if name in value_info else
                            helper.make_tensor_value_info(name, dtype, [None] * rank)
                            for name in names)
    if mode != "baseline":
        model.opset_import.append(helper.make_opsetid("apesm", 1))
        for node in graph.node:
            if not node.domain and node.op_type == op:
                node.domain = "apesm"
                node.op_type = OPS[op]
                node.attribute.extend([
                    helper.make_attribute("apesm_table", ctx.table(mode)),
                    helper.make_attribute("apesm_threads", ctx.threads),
                ])
    for tensor in graph.initializer:
        if tensor.data_location == onnx.TensorProto.EXTERNAL:
            filename = next(item.value for item in tensor.external_data if item.key == "location")
            link = ctx.build / filename
            target = ctx.asset("model").parent / filename
            if not link.is_symlink():
                link.symlink_to(target.resolve())
            if link.resolve() != target.resolve():
                raise ValueError(f"Unexpected ONNX external-weight link: {link}")
    dest = ctx.build / (mode + ("-trace" if trace else "") + ".onnx")
    dest.write_bytes(model.SerializeToString())
    return dest, names if trace else []


def open_model(ctx, op, count, mode, trace=False):
    path, names = ((ctx.asset("model"), []) if mode == "baseline" and not trace
                   else derive(ctx, op, count, mode, trace))
    so = ort.SessionOptions()
    so.intra_op_num_threads = ctx.threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    counter = None
    if mode != "baseline":
        shared = library("onnx")
        counter = Counter(shared)
        so.register_custom_ops_library(str(shared))
    session = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    return session, names, counter


def verify(ctx, op, count, feeds, output):
    reference, tensors, _ = open_model(ctx, op, count, "baseline", trace=True)
    names = tensors + [output]
    wanted = reference.run(names, feeds)
    del reference
    adapted, _, counter = open_model(ctx, op, count, "exact", trace=True)
    got = adapted.run(names, feeds)
    if counter.calls() != count or not counter.multiplies():
        raise AssertionError(f"{op}: incorrect execution coverage: {counter.calls()}")
    for name, a, b in zip(names, wanted, got):
        if not np.array_equal(a, b):
            if a.shape != b.shape:
                raise AssertionError(f"{name}: shapes differ {a.shape} vs {b.shape}")
            differences = np.flatnonzero(a.ravel() != b.ravel())
            loc = differences[0]
            raise AssertionError(f"{name}: {len(differences)} unequal elements, first at "
                                 f"{loc}: {a.flat[loc]} != {b.flat[loc]}")
    return {"status": "pass", "samples": 1, "checked_nodes": counter.calls(),
            "checked_multiplications": counter.multiplies()}

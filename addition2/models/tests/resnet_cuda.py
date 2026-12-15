"""Compare the isolated ResNet CUDA convolution probe with the CPU adapters."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drivers import resnet50
from drivers.onnx_model import derive
from kernels.lut import build as build_tables
from kernels.native import Counter, library
from run import Run, sha256, versions, write_json


def conv_library(work, nvcc, arch):
    source = ROOT / "kernels" / "onnx" / "adapter.cpp"
    library_path = work / "libapesm_resnet_cuda.so"
    subprocess.run([
        nvcc, "-x", "cu", "-std=c++17", "-O3", f"-arch={arch}", "-shared",
        "-Xcompiler=-fPIC,-fopenmp", "-DAPESM_CUDA_CONV",
        "-I", str(ROOT / "kernels"), "-I", str(ROOT / "build" / "include"),
        str(source), "-o", str(library_path),
    ], check=True)
    return library_path


def open_session(path, threads, custom_library=None):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if custom_library:
        options.register_custom_ops_library(str(custom_library))
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def check_outputs(names, want, got):
    for name, expected, actual in zip(names, want, got, strict=True):
        if not np.array_equal(expected, actual):
            unequal = np.count_nonzero(expected != actual) if expected.shape == actual.shape else None
            raise AssertionError(f"{name}: CPU/GPU mismatch ({unequal}, {expected.shape}, {actual.shape})")


def gpu_memory_mib():
    entries = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"
    ], text=True)
    for line in entries.splitlines():
        pid, memory = (token.strip() for token in line.split(",", 1))
        if pid == str(os.getpid()):
            return int(memory)
    raise RuntimeError("CUDA probe process missing from nvidia-smi")


def time_inference(session, feeds, counter, convolution_calls):
    for feed in feeds[:2]:
        session.run([resnet50.OUTPUT], feed)
    counter.reset()
    start = perf_counter()
    outputs = [session.run([resnet50.OUTPUT], feed)[0] for feed in feeds]
    seconds = perf_counter() - start
    assert counter.calls() == convolution_calls * len(feeds)
    return seconds, outputs


def evaluation_config(ctx, samples, tables, args):
    source_paths = [
        Path(__file__), ROOT / "drivers/resnet50.py", ROOT / "drivers/onnx_model.py",
        ROOT / "kernels/apesm.h", ROOT / "kernels/onnx/adapter.cpp",
        ROOT / "kernels/onnx/cuda_conv.cuh",
    ]
    dataset = ctx.asset("dataset")
    digest = hashlib.sha256()
    for path, label in samples:
        info = path.stat()
        row = (str(path.relative_to(dataset)), label, info.st_size, info.st_mtime_ns)
        digest.update(json.dumps(row).encode() + b"\n")
    return {
        "model_sha256": sha256(ctx.asset("model")),
        "samples_sha256": digest.hexdigest(),
        "sample_count": len(samples),
        "tables": tables["tables"],
        "code": {str(path.relative_to(ROOT)): sha256(path) for path in source_paths},
        "versions": versions(),
        "cpu_threads": args.threads,
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "cuda_arch": args.arch,
    }


def full_evaluation(ctx, samples, tables, args, cuda, counter):
    directory = ROOT / "results" / "resnet_cuda" / "full"
    config = evaluation_config(ctx, samples, tables, args)
    if config["model_sha256"] != ctx.model["sha256"]:
        raise ValueError("ResNet model file differs from the asset manifest")
    comparison = {}
    for mode in ("baseline", "hp", "lp"):
        result_path = directory / f"{mode}.json"
        result = {"configuration": config, "mode": mode,
                  "backend": "cpu" if mode == "baseline" else "cuda_convolutions",
                  "images": 0, "correct": 0, "wall_seconds": 0.0, "inference_seconds": 0.0,
                  "conv_calls": 0, "replaced_multiplications": 0, "observed_process_mib": 0}
        if result_path.is_file():
            result = json.loads(result_path.read_text())
            if result["configuration"] != config or result["mode"] != mode:
                raise ValueError(f"Full evaluation configuration changed for {result_path}")
        print(json.dumps({"mode": mode, "starting_image": result["images"],
                          "total_images": len(samples)}), flush=True)
        if result["images"] < len(samples):
            use_cuda = mode != "baseline"
            path = derive(ctx, resnet50.OP, resnet50.COUNT, mode, False)[0] if use_cuda else ctx.asset("model")
            session = open_session(path, args.threads, cuda if use_cuda else None)
            for image, _ in samples[:2]:
                session.run([resnet50.OUTPUT], {"data": resnet50.input_image(image)})
            for offset in range(result["images"], len(samples), 500):
                block = samples[offset:offset + 500]
                if use_cuda:
                    counter.reset()
                start = perf_counter()
                inference = 0.0
                for path, label in block:
                    feed = {"data": resnet50.input_image(path)}
                    inference_start = perf_counter()
                    logits, = session.run([resnet50.OUTPUT], feed)
                    inference += perf_counter() - inference_start
                    result["correct"] += int(logits.argmax() == label)
                result["wall_seconds"] += perf_counter() - start
                result["inference_seconds"] += inference
                if use_cuda:
                    calls = counter.calls()
                    if calls != resnet50.COUNT * len(block):
                        raise AssertionError(f"Invalid ResNet-50 convolution coverage for {mode}")
                    result["conv_calls"] += calls
                    result["replaced_multiplications"] += counter.multiplies()
                    memory_mib = gpu_memory_mib()
                    if memory_mib >= 20 * 1024:
                        raise RuntimeError(f"CUDA evaluation exceeded its 20 GiB budget: {memory_mib} MiB")
                    result["observed_process_mib"] = max(result["observed_process_mib"], memory_mib)
                result["images"] += len(block)
                result["top1"] = result["correct"] / result["images"]
                write_json(result_path, result)
                print(json.dumps({key: result[key] for key in
                                  ("mode", "images", "top1", "wall_seconds",
                                   "inference_seconds", "observed_process_mib")}), flush=True)
            del session
        if mode != "baseline" and result["conv_calls"] != resnet50.COUNT * len(samples):
            raise AssertionError(f"Incomplete convolution coverage for {mode}")
        comparison[mode] = {key: value for key, value in result.items() if key != "configuration"}
        comparison[mode]["images_per_second"] = result["images"] / result["wall_seconds"]
    for mode in ("hp", "lp"):
        comparison[mode]["delta_percentage_points"] = (
            comparison[mode]["top1"] - comparison["baseline"]["top1"]) * 100
    write_json(directory / "comparison.json", {"configuration": config, "results": comparison})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvcc", default=shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc")
    parser.add_argument("--arch", default="sm_120")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--images", type=int, default=8, choices=range(2, 17))
    parser.add_argument("--full", action="store_true", help="Evaluate the full ImageNet set after the probe")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")

    work = ROOT / "build" / "resnet_cuda"
    work.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "models.json").read_text())
    item = next(model for model in manifest["models"] if model["name"] == "ResNet-50")
    ctx = Run(item, work, ROOT / "build" / "lut", True, args.threads)
    tables = build_tables(ctx.tables)
    samples = resnet50.dataset(ctx, item["samples"])
    picks = [samples[17 + i * len(samples) // args.images] for i in range(args.images)]
    feeds = [{"data": resnet50.input_image(path)} for path, _ in picks]
    labels = [label for _, label in picks]
    cuda = conv_library(work, args.nvcc, args.arch)
    cpu = library("onnx")
    cpu_counter, cuda_counter = Counter(cpu), Counter(cuda)

    reference_path, names = derive(ctx, resnet50.OP, resnet50.COUNT, "baseline", True)
    reference = open_session(reference_path, args.threads)
    outputs = [resnet50.OUTPUT, *names]
    print(json.dumps({"images": [str(p.relative_to(ctx.asset("dataset"))) for p, _ in picks],
                      "cpu_threads": args.threads, "table_sha256": tables["tables"]}), flush=True)
    peak_mib = 0
    for mode in ("exact", "hp", "lp"):
        trace_path, _ = derive(ctx, resnet50.OP, resnet50.COUNT, mode, True)
        cpu_trace = open_session(trace_path, args.threads, cpu)
        cuda_trace = open_session(trace_path, args.threads, cuda)
        for feed in feeds[:2]:
            cpu_counter.reset()
            cuda_counter.reset()
            cpu_values = cpu_trace.run(outputs, feed)
            gpu_values = cuda_trace.run(outputs, feed)
            assert cpu_counter.calls() == cuda_counter.calls() == resnet50.COUNT
            assert cpu_counter.multiplies() == cuda_counter.multiplies() > 0
            check_outputs(outputs, cpu_values, gpu_values)
            if mode == "exact":
                check_outputs(outputs, reference.run(outputs, feed), gpu_values)
        del cpu_trace, cuda_trace
        peak_mib = max(peak_mib, gpu_memory_mib())
        if peak_mib >= 20 * 1024:
            raise RuntimeError(f"CUDA probe exceeded its 20 GiB budget: {peak_mib} MiB")
        print(json.dumps({"mode": mode, "trace_images": 2,
                          "identical_convolutions": resnet50.COUNT, "identical_logits": True,
                          "observed_process_mib": peak_mib}), flush=True)
        if mode == "exact":
            continue

        path, _ = derive(ctx, resnet50.OP, resnet50.COUNT, mode, False)
        cpu_session = open_session(path, args.threads, cpu)
        gpu_session = open_session(path, args.threads, cuda)
        cpu_time, cpu_logits = time_inference(cpu_session, feeds, cpu_counter, resnet50.COUNT)
        gpu_time, gpu_logits = time_inference(gpu_session, feeds, cuda_counter, resnet50.COUNT)
        assert cpu_counter.multiplies() == cuda_counter.multiplies() > 0
        check_outputs([f"logits image {i}" for i in range(len(feeds))], cpu_logits, gpu_logits)
        correct = sum(int(logits.argmax()) == label for logits, label in zip(gpu_logits, labels))
        peak_mib = max(peak_mib, gpu_memory_mib())
        if peak_mib >= 20 * 1024:
            raise RuntimeError(f"CUDA probe exceeded its 20 GiB budget: {peak_mib} MiB")
        print(json.dumps({"mode": mode, "images": len(feeds), "correct": correct,
                          "cpu_seconds": cpu_time, "gpu_seconds": gpu_time,
                          "speedup": cpu_time / gpu_time,
                          "observed_process_mib": peak_mib}), flush=True)
        del cpu_session, gpu_session

    if args.full:
        del reference
        full_evaluation(ctx, samples, tables, args, cuda, cuda_counter)


if __name__ == "__main__":
    main()

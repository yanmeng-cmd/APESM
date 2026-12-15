"""Reuse the pinned ApproxFlow inference code on a generated working copy."""
from pathlib import Path
import re
import shutil
import subprocess

from kernels.lut import ROOT, digest


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected ApproxFlow source. Expected one instance of {old!r}")
    return text.replace(old, new)


def prepare(ctx):
    upstream = ctx.asset("model").parents[1]
    work = ctx.build / "ApproxFlow"
    executable = work / "inference" / "lenet"
    signature = f"{digest(Path(__file__))}:{digest(ROOT / 'kernels/apesm.h')}"
    ready = work / "source.sha256"
    if executable.is_file() and ready.is_file() and ready.read_text() == signature:
        return executable

    work.mkdir(parents=True, exist_ok=True)
    for name in ("Headers", "Tests"):
        shutil.copytree(upstream / name, work / name, dirs_exist_ok=True)
    for name in ("Data", "Weights"):
        dest = work / name
        if not dest.is_symlink():
            dest.symlink_to((upstream / name).resolve())

    array_file = work / "Headers/NDArrayApproxCPU.h"
    source = array_file.read_text()
    signature_fragment = "const std::vector<AccumType> &bias)"
    declaration = next(line for line in source.splitlines() if "static NDArrayApproxCPU matMADReLU(" in line)
    source = replace(source, declaration,
                     declaration.replace(signature_fragment, "const std::vector<AccumType> &bias, bool convolution=false)"))
    start = source.index("NDArrayApproxCPU<Scalar>::matMADReLU(")
    body = source[start:]
    body = replace(body, "AddType ZReLU, const NDArrayApproxCPU &arr1, const NDArrayApproxCPU &arr2, const std::vector<AccumType> &bias)",
                   "AddType ZReLU, const NDArrayApproxCPU &arr1, const NDArrayApproxCPU &arr2, const std::vector<AccumType> &bias, bool convolution)")
    body = replace(body, "float scale_f = arr1._S * arr2._S / SReLU;",
                   """const bool use_apesm = convolution && apesm_conv;
    float scale_f = arr1._S * arr2._S / SReLU;""")
    body = replace(body, "tmpSum3 += _approxMul(arr1._array[tmp1], tmp._array[tmp2]);",
                   """tmpSum3 += use_apesm
                    ? apesm_conv->signed_product(int32_t(arr1._array[tmp1]) - int32_t(arr1._Z),
                                                 int32_t(tmp._array[tmp2]) - int32_t(tmp._Z))
                    : _approxMul(arr1._array[tmp1], tmp._array[tmp2]);""")
    body = replace(body, "tmpSum = tmpSum - arr1._Z * tmpSum2 - tmp._Z * tmpSum1 + tmpSum3 + bias[jdx];",
                   """tmpSum = use_apesm ? tmpSum3 + bias[jdx]
                : tmpSum - arr1._Z * tmpSum2 - tmp._Z * tmpSum1 + tmpSum3 + bias[jdx];""")
    array_file.write_text(source[:start] + body)

    ops_file = work / "Headers/OpsQuant/NeuralNet.h"
    source = replace(ops_file.read_text(),
                     "NDArrayType tmp = NDArrayType::matMADReLU(_S, _Z, _col, ref2, *_biases);",
                     """NDArrayType tmp = NDArrayType::matMADReLU(_S, _Z, _col, ref2, *_biases, true);
    if (apesm_conv) apesm_count.fetch_add(_col.size() * ref2.shape()[1], std::memory_order_relaxed);
    if (apesm_trace.is_open()) {
        for (size_t i = 0; i < tmp.size(); ++i) apesm_trace.put(static_cast<char>(tmp[i]));
    }""")
    ops_file.write_text(source)

    utils = work / "Tests/Utils.h"
    source = utils.read_text()
    start, end = source.index("vector<vector<float>> getImages()"), source.index("vector<vector<float>> getImagesFashion()")
    section = source[start:end].replace("getImages()", "getImages(size_t count=10000)")
    section = section.replace("getLabels()", "getLabels(size_t count=10000)")
    section = section.replace("idx < 10000", "idx < count").replace("data(10000)", "data(count)")
    utils.write_text(source[:start] + section + source[end:])

    test = work / "Tests/TestQuantArray0.h"
    source = test.read_text()
    end = source.index("int testFashionMNIST(")
    first = replace(source[:end], 'int testMNIST(const string lutfile = "../Utils/LUT_HEAM.txt")',
                    "int testMNIST(const string &lutfile, size_t limit, size_t thread_limit)")
    first = replace(first, "const size_t NUMTHREADS = 20;",
                    "const size_t NUMTHREADS = std::min(thread_limit, limit);")
    first = replace(first, "getImages();", "getImages(limit);")
    first = replace(first, "getLabels();", "getLabels(limit);")
    first = replace(first, "size_t TestSize = 10000;", "size_t TestSize = limit;")
    loop = "for(size_t idx = 0; idx < TestSize; idx+=NUMTHREADS)\n    {"
    batch_start = first.index(loop)
    batch = replace(first[batch_start:], loop, loop +
                    "\n        const size_t batch_size = std::min(NUMTHREADS, TestSize - idx);")
    batch = replace(batch, "#pragma omp parallel for num_threads(NUMTHREADS)",
                    "#pragma omp parallel for num_threads(batch_size)")
    if batch.count("jdx < NUMTHREADS") != 3:
        raise ValueError("Unexpected batch loops in ApproxFlow MNIST evaluation")
    first = first[:batch_start] + batch.replace("jdx < NUMTHREADS", "jdx < batch_size")
    first = replace(first, "size_t label = fc2_pool[jdx]->value().posmax();",
                    """const auto &output = fc2_pool[jdx]->value();
            size_t label = output.posmax();
            if (apesm_trace.is_open()) {
                for (size_t i = 0; i < output.size(); ++i) apesm_trace.put(static_cast<char>(output[i]));
            }
            cout << "APESM_RESULT " << labels[idx+jdx] << " " << label << endl;""")
    test.write_text(first + source[end:])

    main = work / "main.cpp"
    main.write_text(r'''
#include <atomic>
#include <fstream>
#include <iostream>
#include <memory>
#include "apesm.h"

static std::unique_ptr<apesm::Multiplier> apesm_conv;
static std::ofstream apesm_trace;
static std::atomic<uint64_t> apesm_count{0};

#include "Tests/TestQuantArray0.h"

int main(int argc, char** argv) {
  if (argc != 6) return 2;
  try {
    const size_t samples = std::stoul(argv[3]);
    const size_t threads = std::stoul(argv[5]);
    if (!samples || samples > 10000 || !threads)
      throw std::runtime_error("Invalid MNIST sample count or thread limit");
    if (std::string(argv[2]) != "baseline")
      apesm_conv.reset(new apesm::Multiplier(std::string(argv[2]) == "exact" ? "" : argv[2]));
    if (std::string(argv[4]) != "-") {
      apesm_trace.open(argv[4], std::ios::binary);
      if (!apesm_trace) throw std::runtime_error("Cannot open trace file");
    }
    // Trace bytes are written in model order for the small exact comparison.
    testMNIST(argv[1], samples, apesm_trace.is_open() ? 1 : threads);
    std::cout << "APESM_COUNT " << apesm_count.load(std::memory_order_relaxed) << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
''')
    executable.parent.mkdir(exist_ok=True)
    subprocess.run(["g++", "-std=c++17", "-O2", "-fopenmp", "-I", str(ROOT / "kernels"),
                    str(main), "-o", str(executable)], check=True)
    ready.write_text(signature)
    return executable


def predict(ctx, mode, limit, trace=None):
    executable = prepare(ctx)
    table = {"baseline": "baseline", "exact": "exact"}.get(mode, ctx.table(mode))
    proc = subprocess.run([str(executable), str(ctx.tables / "exact.txt"), table, str(limit),
                           str(trace) if trace else "-", str(ctx.threads)], cwd=executable.parent,
                          capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr or proc.stdout[-2000:])
    predictions = [(int(y), int(pred)) for y, pred in
                   re.findall(r"^APESM_RESULT (\d+) (\d+)$", proc.stdout, re.M)]
    matched = re.search(r"^APESM_COUNT (\d+)$", proc.stdout, re.M)
    if len(predictions) != limit or not matched:
        raise ValueError("Unexpected ApproxFlow inference output")
    return predictions, int(matched.group(1))


def exact(ctx):
    original = ctx.build / "baseline.bin"
    adapted = ctx.build / "exact.bin"
    truth, _ = predict(ctx, "baseline", 2, original)
    result, multiplies = predict(ctx, "exact", 2, adapted)
    if truth != result or original.read_bytes() != adapted.read_bytes() or not multiplies:
        raise AssertionError("LeNet convolution or final-output trace differs")
    return {"status": "pass", "samples": 2, "checked_convolution_nodes": 3,
            "sample_selection": {"mnist_indices": [0, 1]}, "checked_multiplications": multiplies,
            "compared_tensor_bytes": original.stat().st_size}


def evaluate(ctx, mode):
    limit = 2 if ctx.smoke else ctx.model["samples"]
    predictions, multiplies = predict(ctx, mode, limit)
    return {"samples": limit, "top1": sum(y == pred for y, pred in predictions) / limit,
            "sample_selection": {"mnist_index_range": [0, limit]},
            "replaced_multiplications": multiplies,
            "target_multiplications": limit * (28*28*16*25 + 14*14*32*25*16 + 7*7*64*25*32),
            "convolution_nodes": 3 if multiplies else 0}

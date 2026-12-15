"""Fetch the runtime ABI headers pinned to this project's adapters."""
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor

DEST = Path(__file__).resolve().parents[1] / "build/include"
ORT = "https://cdn.jsdelivr.net/gh/microsoft/onnxruntime@v1.23.2/include/onnxruntime/core/session/"
TF = "https://raw.githubusercontent.com/tensorflow/tensorflow/v2.19.0/"
ORT_HEADERS = ("onnxruntime_c_api.h", "onnxruntime_ep_c_api.h", "onnxruntime_cxx_api.h",
               "onnxruntime_cxx_inline.h", "onnxruntime_float16.h")
TF_HEADERS = (
    "tensorflow/lite/core/c/common.h", "tensorflow/lite/core/c/c_api_types.h",
    "tensorflow/lite/builtin_ops.h", "tensorflow/lite/core/c/builtin_op_data.h",
    "tensorflow/compiler/mlir/lite/core/c/builtin_op_data.h",
    "tensorflow/compiler/mlir/lite/core/c/tflite_types.h",
)


def fetch(item):
    base, name = item
    path = DEST / name
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(base + name, timeout=30) as response:
        content = response.read()
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)
    print(name, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, [(ORT, n) for n in ORT_HEADERS] + [(TF, n) for n in TF_HEADERS]))

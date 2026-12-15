"""Build and load the native runtime libraries when an adapted mode is used."""
import ctypes
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def library(name):
    source = ROOT / "kernels" / name / "adapter.cpp"
    include = ROOT / "build/include"
    dst = ROOT / "build" / f"libapesm_{name}.so"
    headers = sorted(include.rglob("*.h"))
    prerequisites = [source, ROOT / "kernels/apesm.h", Path(__file__), *headers]
    if not dst.exists() or any(p.stat().st_mtime_ns > dst.stat().st_mtime_ns for p in prerequisites):
        tmp = dst.with_suffix(f".{os.getpid()}.so")
        subprocess.run(["g++", "-std=c++17", "-O3", "-fPIC", "-shared", "-fopenmp",
                        "-I", str(ROOT / "kernels"), "-I", str(include),
                        str(source), "-o", str(tmp)], check=True)
        tmp.replace(dst)
    return dst


class Counter:
    def __init__(self, path):
        handle = ctypes.CDLL(str(path))
        self.multiplies = handle.apesm_multiplications
        self.multiplies.restype = ctypes.c_uint64
        self.calls = handle.apesm_calls
        self.calls.restype = ctypes.c_uint64
        self.reset = handle.apesm_reset_stats
        self.reset.restype = None
        self.reset()

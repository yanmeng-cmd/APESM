#!/usr/bin/env python3
"""Compile the source-verified CUDA ONNX adapter for the local GPU."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

MODEL=Path(__file__).resolve().parents[1]/'models'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--arch',default=os.environ.get('CUDA_ARCH'));a=p.parse_args()
    import torch
    arch=a.arch or ('sm_%d%d'%torch.cuda.get_device_capability(0))
    nvcc=shutil.which('nvcc')
    if not nvcc:raise SystemExit('nvcc not found; add the CUDA toolkit bin directory to PATH')
    target=MODEL/'build/libapesm_onnx_cuda.so';target.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run([nvcc,'-x','cu','-std=c++17','-O3','-arch='+arch,'-shared','-Xcompiler=-fPIC,-fopenmp','-DAPESM_CUDA_MATMUL','-I',str(MODEL/'kernels'),'-I',str(MODEL/'build/include'),str(MODEL/'kernels/onnx/adapter.cpp'),'-o',str(target)],check=True)
    print(target)


if __name__=='__main__':main()

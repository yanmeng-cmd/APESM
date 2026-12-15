"""Integer convolution for training, using the deployment CPU math as reference."""
import ctypes as C
import math
from pathlib import Path

import numpy as np
import torch

from kernels.native import library


def requantization(input_scale, weight_scale, output_scale, zero, relu6):
    # Legacy UINT8 TFLite rounds the product of scales to float32 first.
    factor, shift = math.frexp(float(np.float32(input_scale * weight_scale)) / output_scale)
    q = math.floor(factor * (1 << 31) + 0.5)
    if q == 1 << 31:
        q //= 2
        shift += 1
    if shift < -31:
        q, shift = 0, 0
    if not 0 < input_scale or not 0 < weight_scale or not 0 < output_scale or shift > 7:
        raise ValueError("Unsupported convolution quantization")
    high = min(255, zero + math.floor(float(np.float32(6 / output_scale)) + 0.5))
    return q, shift, zero if relu6 else 0, high if relu6 else 255


class CpuConvolution:
    def __init__(self, table: Path, threads: int):
        lib = C.CDLL(str(library("tflite")))
        lib.apesm_training_multiplier.argtypes = [C.c_char_p]
        lib.apesm_training_multiplier.restype = C.c_void_p
        lib.apesm_training_free.argtypes = [C.c_void_p]
        lib.apesm_training_free.restype = None
        ptr = C.c_void_p
        lib.apesm_training_conv.argtypes = [ptr] * 5 + [C.c_int] * 8 + [ptr, C.c_int]
        lib.apesm_training_conv.restype = C.c_int
        self.lib = lib
        self.exact = lib.apesm_training_multiplier(b"")
        self.lp = lib.apesm_training_multiplier(str(table).encode())
        self.threads = threads
        if not self.exact or not self.lp:
            raise ValueError("Cannot initialize CPU multiplier tables")

    def __del__(self):
        if hasattr(self, "lib"):
            self.lib.apesm_training_free(self.exact)
            self.lib.apesm_training_free(self.lp)

    def __call__(self, x, w, b, shape, depthwise, quantization, lp):
        out = torch.empty((shape[0], *shape[4:7]), dtype=torch.uint8)
        dims = np.asarray(shape, dtype=np.int32)
        status = self.lib.apesm_training_conv(
            self.lp if lp else self.exact, x.data_ptr(), w.data_ptr(),
            b.data_ptr(), dims.ctypes.data, depthwise, *quantization,
            out.data_ptr(), self.threads,
        )
        if status:
            raise RuntimeError("CPU convolution rejected training tensor shape")
        return out


class GpuConvolution:
    def __init__(self, table: Path, device: torch.device):
        try:
            from .cuda import build_slope_table, conv_weight_grad, convolution
        except ImportError as exc:
            raise RuntimeError("CUDA training requires the Triton bundled with CUDA PyTorch") from exc
        values = np.fromfile(table, dtype="<u2").astype(np.int32)
        if values.size != 65536:
            raise ValueError("Expected all 65536 entries in RTL LP table")
        self.table = torch.as_tensor(values, device=device)
        self.convolution = convolution
        self._build_slope = build_slope_table
        self._conv_weight_grad = conv_weight_grad
        self._slope_tables = {}

    def slope_table(self, radius):
        if radius not in self._slope_tables:
            self._slope_tables[radius] = self._build_slope(self.table, radius)
        return self._slope_tables[radius]

    def weight_grad(self, x, w, dy, shape, depthwise, za, zw, sx, radius):
        return self._conv_weight_grad(x, w, dy, self.slope_table(radius), shape, depthwise, za, zw, sx)

    def __call__(self, x, w, b, shape, depthwise, quantization, lp):
        return self.convolution(x, w, b, self.table, shape, depthwise, quantization, lp)

    def with_clip_status(self, x, w, b, shape, depthwise, quantization, lp):
        return self.convolution(x, w, b, self.table, shape, depthwise, quantization, lp,
                                clip_status=True)

"""Trainable shadow of the deployed SSD-MobileNetV1, with fixed quantization."""
from pathlib import Path
from typing import NamedTuple

from flatbuffers import flexbuffers
import numpy as np
import tflite
import torch
from torch import nn
from torch.nn import functional as F

from .kernels import requantization


class TensorValue(NamedTuple):
    code: torch.Tensor
    real: torch.Tensor | None


class ForwardValue(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, proxy):
        return value

    @staticmethod
    def backward(ctx, gradient):
        return None, gradient


class LutConvHook(torch.autograd.Function):
    """Use real LP-LUT local differences for the backward weight gradient."""

    @staticmethod
    def forward(ctx, proxy, weight_param, x_code, w_code, mask, kernel, shape, depthwise, za, zw, sx, radius):
        ctx.save_for_backward(x_code, w_code, mask)
        ctx.meta = (kernel, shape, depthwise, za, zw, sx, radius)
        return proxy

    @staticmethod
    def backward(ctx, gradient):
        x_code, w_code, mask = ctx.saved_tensors
        kernel, shape, depthwise, za, zw, sx, radius = ctx.meta
        grad_masked = gradient * mask if mask is not None else gradient
        dw = kernel.weight_grad(x_code, w_code, grad_masked, shape, depthwise, za, zw, sx, radius)
        return gradient, dw, None, None, None, None, None, None, None, None, None, None


def round_away(value):
    return value.sign() * (value.abs() + 0.5).floor()


class Conv(nn.Module):
    def __init__(self, graph, op, depthwise, constant):
        super().__init__()
        self.source, self.filter, self.bias_id = map(int, op.InputsAsNumpy())
        self.output = int(op.Outputs(0))
        x, w, b, y = [graph.Tensors(i) for i in
                      (self.source, self.filter, self.bias_id, self.output)]
        self.name = y.Name().decode("utf-8")
        u8, i32 = tflite.TensorType.UINT8, tflite.TensorType.INT32
        if (x.Type(), w.Type(), b.Type(), y.Type()) != (u8, u8, i32, u8):
            raise ValueError("Expected UINT8 inputs and weights with INT32 bias")
        self.sx, za = quantization(x)
        self.sw, self.zw = quantization(w)
        self.sb, zb = quantization(b)
        self.sy, self.zo = quantization(y)
        if zb != 0 or not np.isclose(self.sb, self.sx * self.sw, rtol=1e-6, atol=0):
            raise ValueError("Invalid bias quantization")
        option = tflite.DepthwiseConv2DOptions() if depthwise else tflite.Conv2DOptions()
        table = op.BuiltinOptions()
        option.Init(table.Bytes, table.Pos)
        stride = option.StrideH(), option.StrideW()
        dilation = option.DilationHFactor(), option.DilationWFactor()
        ih, iw, ic = map(int, x.ShapeAsNumpy()[1:])
        oh, ow, oc = map(int, y.ShapeAsNumpy()[1:])
        kh, kw = map(int, w.ShapeAsNumpy()[1:3])
        self.depthwise = depthwise
        if depthwise and (oc != ic or option.DepthMultiplier() != 1):
            raise ValueError("Expected unit depth multiplier")
        if option.Padding() == tflite.Padding.SAME:
            height = max(0, (oh - 1) * stride[0] + (kh - 1) * dilation[0] + 1 - ih)
            width = max(0, (ow - 1) * stride[1] + (kw - 1) * dilation[1] + 1 - iw)
        elif option.Padding() == tflite.Padding.VALID:
            height = width = 0
        else:
            raise ValueError("Unsupported padding")
        self.pad = width // 2, (width + 1) // 2, height // 2, (height + 1) // 2
        self.geometry = (ih, iw, ic, oh, ow, oc, kh, kw, *stride, *dilation,
                         self.pad[2], self.pad[0])
        activation = option.FusedActivationFunction()
        self.relu6 = activation == tflite.ActivationFunctionType.RELU6
        self.gate_lp_clipping = False
        self.lut_grad_radius = 0
        if not self.relu6 and activation != tflite.ActivationFunctionType.NONE:
            raise ValueError("Unsupported fused activation")
        self.quant = (za, self.zw, self.zo,
                      *requantization(self.sx, self.sw, self.sy, self.zo, self.relu6))
        self.weight = nn.Parameter(torch.from_numpy(
            (constant(w, 'u1').astype(np.float32) - self.zw) * self.sw))
        self.bias = nn.Parameter(torch.from_numpy(
            constant(b, '<i4').astype(np.float32) * self.sb))
        # Leave sufficient range for the largest legal centered dot product.
        self.bias_limit = np.iinfo(np.int32).max - 65535 * kh * kw * (1 if depthwise else ic)

    def quantized_weights(self):
        # Quantize the same stored FP32 shadow in FP64 on both CPU and GPU.
        # FP32 division can disagree by one code near half-integer boundaries.
        w = (round_away(self.weight.detach().double() / self.sw) + self.zw).clamp(0, 255)
        b = round_away(self.bias.detach().double() / self.sb)
        return w.to(torch.uint8), b.clamp(-self.bias_limit, self.bias_limit).to(torch.int32)

    def forward(self, value, kernel, lp, gradients):
        w, b = self.quantized_weights()
        shape = (len(value.code), *self.geometry)
        clipped = None
        if gradients and lp and self.gate_lp_clipping:
            code, clipped = kernel.with_clip_status(value.code, w, b, shape,
                                                     self.depthwise, self.quant, lp)
        else:
            code = kernel(value.code, w, b, shape, self.depthwise, self.quant, lp)
        if not gradients:
            return TensorValue(code, None)
        use_lut_grad = bool(lp and self.lut_grad_radius > 0 and self.weight.requires_grad)
        weight_src = self.weight.detach() if use_lut_grad else self.weight
        weight = ForwardValue.apply((w.float() - self.zw) * self.sw, weight_src)
        bias = ForwardValue.apply(b.float() * self.sb, self.bias)
        channels = self.geometry[2]
        if self.depthwise:
            weight = weight.permute(3, 0, 1, 2)
        else:
            weight = weight.permute(0, 3, 1, 2)
        proxy = F.conv2d(F.pad(value.real.permute(0, 3, 1, 2), self.pad), weight,
                         bias, stride=self.geometry[8:10], dilation=self.geometry[10:12],
                         groups=channels if self.depthwise else 1)
        proxy = proxy.permute(0, 2, 3, 1)
        clip_mask = (clipped == 0).float() if clipped is not None else None
        if clip_mask is not None:
            proxy = proxy * clip_mask
        elif self.relu6:
            proxy = proxy.clamp(0, 6)
        if use_lut_grad:
            # Inject the weight gradient through the real LP-LUT local slope.
            proxy = LutConvHook.apply(
                proxy, self.weight, value.code, w, clip_mask,
                kernel, shape, self.depthwise, self.quant[0], self.zw, self.sx, self.lut_grad_radius,
            )
        real = ForwardValue.apply((code.float() - self.zo) * self.sy, proxy)
        return TensorValue(code, real)


def quantization(tensor):
    q = tensor.Quantization()
    if q.ScaleLength() != 1 or q.ZeroPointLength() != 1 or not q.Scale(0) > 0:
        raise ValueError("Expected scalar affine quantization")
    return float(q.Scale(0)), int(q.ZeroPoint(0))


class MobileSSD(nn.Module):
    def __init__(self, model_path: Path):
        super().__init__()
        self.original = model_path.read_bytes()
        self.flat = tflite.Model.GetRootAsModel(self.original, 0)
        graph = self.flat.Subgraphs(0)
        if self.flat.SubgraphsLength() != 1 or graph.InputsLength() != 1:
            raise ValueError("Expected a single SSD graph and input")
        self.input_id = int(graph.Inputs(0))
        self.input_quant = quantization(graph.Tensors(self.input_id))
        self.layers = nn.ModuleList()
        self.steps = []
        self.buffers = {}
        kind = tflite.BuiltinOperator
        for i in range(graph.OperatorsLength()):
            op = graph.Operators(i)
            opcode = self.flat.OperatorCodes(op.OpcodeIndex())
            code = opcode.BuiltinCode()
            inputs = list(map(int, op.InputsAsNumpy()))
            output = int(op.Outputs(0))
            if code in (kind.CONV_2D, kind.DEPTHWISE_CONV_2D):
                layer = Conv(graph, op, code == kind.DEPTHWISE_CONV_2D, self.constant)
                self.steps.append(("conv", len(self.layers)))
                self.layers.append(layer)
                for idx in (layer.filter, layer.bias_id):
                    self.buffers[idx] = graph.Tensors(idx).Buffer()
            elif code == kind.RESHAPE:
                if quantization(graph.Tensors(inputs[0])) != quantization(graph.Tensors(output)):
                    raise ValueError("RESHAPE changes quantization")
                self.steps.append(("reshape", inputs[0], output,
                                   tuple(map(int, graph.Tensors(output).ShapeAsNumpy()[1:]))))
            elif code == kind.CONCATENATION:
                option = tflite.ConcatenationOptions()
                table = op.BuiltinOptions()
                option.Init(table.Bytes, table.Pos)
                if option.FusedActivationFunction() != tflite.ActivationFunctionType.NONE:
                    raise ValueError("Unsupported CONCATENATION activation")
                qs = [quantization(graph.Tensors(t)) for t in inputs]
                self.steps.append(("concat", inputs, output, option.Axis(), qs,
                                   quantization(graph.Tensors(output))))
            elif code == kind.LOGISTIC:
                self.logit_id = inputs[0]
            elif code == kind.CUSTOM and opcode.CustomCode() == b"TFLite_Detection_PostProcess":
                self.box_id = inputs[0]
                anchor = graph.Tensors(inputs[2])
                s, z = quantization(anchor)
                self.register_buffer("anchors", torch.from_numpy(
                    (self.constant(anchor, 'u1').astype(np.float32) - z) * s))
                opts = flexbuffers.Loads(op.CustomOptionsAsNumpy().tobytes())
                self.scales = tuple(opts[f"{d}_scale"] for d in ("y", "x", "h", "w"))
                self.classes = opts["num_classes"] + 1
            else:
                raise ValueError(f"Unsupported SSD operator {i}: {code}")
        if (len(self.layers) != 47 or sum(c.depthwise for c in self.layers) != 13 or
                len(self.buffers) != 94 or len(set(self.buffers.values())) != 94):
            raise ValueError("Expected the 47-layer COCO SSD-MobileNetV1 deployment model")
        self.box_quant = quantization(graph.Tensors(self.box_id))
        self.logit_quant = quantization(graph.Tensors(self.logit_id))

    def constant(self, tensor, dtype):
        data = self.flat.Buffers(tensor.Buffer()).DataAsNumpy()
        return data.view(dtype).reshape(tensor.ShapeAsNumpy())

    def forward(self, image, kernel, lp=True, capture=False, feature_outputs=()):
        gradients = torch.is_grad_enabled()
        s, z = self.input_quant
        values = {self.input_id: TensorValue(image, (image.float() - z) * s if gradients else None)}
        for kind, *args in self.steps:
            if kind == "conv":
                layer = self.layers[args[0]]
                values[layer.output] = layer(values[layer.source], kernel, lp, gradients)
            elif kind == "reshape":
                source, output, dims = args
                code, real = values[source]
                shape = (len(image), *dims)
                values[output] = TensorValue(code.reshape(shape), real.reshape(shape) if gradients else None)
            else:
                sources, output, axis, scales, (sy, zy) = args
                codes, reals = [], []
                for src, (sx, zx) in zip(sources, scales):
                    code, real = values[src]
                    if (sx, zx) != (sy, zy):
                        # Follow LiteRT UINT8 ConcatenationWithScaling.
                        ratio = float(np.float32(sx) * (np.float32(1) / np.float32(sy)))
                        offset = float(np.float32(-zx) * np.float32(ratio))
                        code = (round_away(code.float() * ratio + offset) + zy).clamp(0, 255).to(torch.uint8)
                    codes.append(code)
                    if gradients:
                        reals.append(real)
                code = torch.cat(codes, dim=axis)
                real = ForwardValue.apply((code.float() - zy) * sy, torch.cat(reals, dim=axis)) if gradients else None
                values[output] = TensorValue(code, real)
        if capture:
            return {key: value.code for key, value in values.items()}
        outputs = values[self.box_id].real, values[self.logit_id].real
        if feature_outputs:
            return (*outputs, tuple(values[key].real for key in feature_outputs))
        return outputs

    def export(self, destination: Path):
        updated = bytearray(self.original)
        for layer in self.layers:
            params = layer.quantized_weights()
            for idx, value, dtype in zip((layer.filter, layer.bias_id), params, ("u1", "<i4")):
                tensor = self.flat.Buffers(self.buffers[idx])
                field = tensor._tab.Offset(4)
                offset = tensor._tab.Vector(field)
                data = value.cpu().numpy().astype(dtype, copy=False).tobytes()
                if len(data) != tensor.DataLength():
                    raise AssertionError("Export payload changed the tensor size")
                updated[offset:offset+len(data)] = data
        destination.write_bytes(updated)

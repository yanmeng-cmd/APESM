"""Shared projection surrogate gradients for quantized model adaptation."""
import torch
from torch import nn


def attach(real, proxy):
    return real + (proxy - proxy.detach())


class ProjectionSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, source, actual, weight, gain, weight_gradient):
        ctx.save_for_backward(source, weight, gain)
        ctx.weight_gradient=weight_gradient
        return actual

    @staticmethod
    def backward(ctx, gradient):
        source, weight, gain = ctx.saved_tensors
        scaled = gradient * gain
        weight_gradient=None
        if ctx.needs_input_grad[2]:
            weight_gradient = (ctx.weight_gradient(scaled) if ctx.weight_gradient is not None
                               else source.reshape(-1,weight.shape[0]).T @ scaled.reshape(-1,weight.shape[1]))
        return scaled @ weight.T, None, weight_gradient, None, None


class Projection(nn.Module):
    def __init__(self, name, weight, scale, zero, bias):
        super().__init__()
        self.tap = name.removesuffix('/MatMul_quant')+'/MatMul_output_0'
        self.register_buffer('bias',bias)
        self.register_buffer('base_scale',scale)
        self.register_buffer('proxy',(weight.float()-zero.float())*scale)
        self.log_gain=nn.Parameter(torch.zeros(weight.shape[1],device=weight.device))
        self.register_parameter('code_delta',None)
        self.register_buffer('original_codes',None,persistent=False)
        self.register_buffer('zero_point',zero,persistent=False)
        self.weight_gradient=None

    def enable_weight_training(self):
        if self.code_delta is None:
            self.original_codes=(self.proxy/self.base_scale+self.zero_point).round().to(torch.uint8)
            self.code_delta=nn.Parameter(torch.zeros_like(self.proxy))

    def weight_codes(self):
        return (self.original_codes.float()+self.code_delta.detach()).round().clamp(0,255).to(torch.uint8)

    def forward(self,x,trace):
        actual=trace[self.tap]
        weight=self.proxy
        if self.code_delta is not None:
            centered=self.weight_codes().float()-self.zero_point
            weight=(centered+(self.code_delta-self.code_delta.detach()))*self.base_scale
        surrogate=ProjectionSTE.apply(x,actual,weight,self.log_gain.detach().exp(),self.weight_gradient)
        surrogate=surrogate+(self.log_gain-self.log_gain.detach())*actual
        return surrogate if self.bias is None else surrogate+self.bias


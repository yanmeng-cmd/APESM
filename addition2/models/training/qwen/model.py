"""Surrogate gradients through the native Qwen INT8 projection traces."""
import json
import re

import onnx
from onnx import numpy_helper
import torch
from torch import nn
import torch.nn.functional as F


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


def rms(x, weight, eps):
    return (x / torch.sqrt(x.square().mean(dim=-1,keepdim=True)+eps))*weight


def rotary(x,cos,sin):
    a,b=x.chunk(2,dim=-1)
    return x*cos + torch.cat((-b,a),dim=-1)*sin


class Block(nn.Module):
    def __init__(self,i,projections,tensor,config):
        super().__init__()
        prefix=f'model.layers.{i}'
        self.name=f'/model/layers.{i}/Add'
        self.register_buffer('input_weight',tensor(prefix+'.input_layernorm.weight'))
        self.register_buffer('post_weight',tensor(prefix+'.post_attention_layernorm.weight'))
        self.proj=nn.ModuleDict(projections)
        self.eps=config['rms_norm_eps']
        self.heads=config['num_attention_heads']
        self.kv=config['num_key_value_heads']
        self.width=config['hidden_size']//self.heads

    def forward(self,x,cos,sin,mask,trace):
        b,t,_=x.shape
        normalized=rms(x,self.input_weight,self.eps)
        q=self.proj['q_proj'](normalized,trace).view(b,t,self.heads,self.width).transpose(1,2)
        k=self.proj['k_proj'](normalized,trace).view(b,t,self.kv,self.width).transpose(1,2)
        v=self.proj['v_proj'](normalized,trace).view(b,t,self.kv,self.width).transpose(1,2)
        q,k=rotary(q,cos,sin),rotary(k,cos,sin)
        repeat=self.heads//self.kv
        k,v=k.repeat_interleave(repeat,dim=1),v.repeat_interleave(repeat,dim=1)
        factor=self.width**-.25
        scores=(q*factor) @ (k.transpose(-1,-2)*factor)
        weights=F.softmax(scores.masked_fill(mask,torch.finfo(scores.dtype).min),dim=-1)
        y=(weights @ v).transpose(1,2).contiguous().view(b,t,-1)
        x=attach(trace[self.name+'_output_0'],x+self.proj['o_proj'](y,trace))
        normalized=rms(x,self.post_weight,self.eps)
        gate=self.proj['gate_proj'](normalized,trace)
        up=self.proj['up_proj'](normalized,trace)
        return attach(trace[self.name+'_1_output_0'],x+self.proj['down_proj'](F.silu(gate)*up,trace))


class QwenLP(nn.Module):
    PROJECTIONS={'q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'}

    def __init__(self,source,device):
        super().__init__()
        cfg=json.loads((source.parent.parent/'config.json').read_text())
        graph=onnx.load(source).graph
        init={t.name:t for t in graph.initializer}
        def tensor(name):
            return torch.from_numpy(numpy_helper.to_array(init[name]).copy()).to(device)
        root='/model/layers.0/self_attn/rotary_emb/Constant'
        self.register_buffer('cos',tensor(root+'_output_0'))
        self.register_buffer('sin',tensor(root+'_5_output_0'))
        word='model.embed_tokens.weight'
        word_codes=tensor(word+'_quantized')
        words=(word_codes.float()-tensor(word+'_zero_point').float())*tensor(word+'_scale')
        self.register_buffer('words',words)
        self.register_buffer('output_weight',tensor('model.norm.weight'))
        self.eps=cfg['rms_norm_eps']
        layers=[{} for _ in range(cfg['num_hidden_layers'])]
        for node in graph.node:
            if node.op_type!='MatMulInteger':
                continue
            match=re.fullmatch(r'/model/layers\.(\d+)/(?:self_attn|mlp)/(\w+)/MatMul_quant',node.name)
            if not match:
                raise ValueError(f'Unexpected projection {node.name}')
            i,name=int(match[1]),match[2]
            weight=node.input[1]
            scale=weight.removesuffix('_quantized')+'_scale'
            bias=f'model.layers.{i}.self_attn.{name}.bias'
            if init[scale].dims or init[node.input[3]].dims:
                raise ValueError('Expected scalar weight quantization')
            layers[i][name]=Projection(node.name,tensor(weight),tensor(scale),tensor(node.input[3]),
                                       tensor(bias) if bias in init else None)
        if len(layers)!=24 or any(layer.keys()!=self.PROJECTIONS for layer in layers):
            raise ValueError('Expected all 168 integer projections')
        self.layers=nn.ModuleList(Block(i,v,tensor,cfg) for i,v in enumerate(layers))

    def forward(self, ids, trace):
        t=ids.shape[1]
        cos,sin=self.cos[:t],self.sin[:t]
        mask=torch.ones((t,t),dtype=torch.bool,device=ids.device).triu(1)
        y=F.embedding(ids,self.words)
        for layer in self.layers:
            y=layer(y,cos,sin,mask,trace)
        return attach(trace['logits'],rms(y,self.output_weight,self.eps) @ self.words.T)

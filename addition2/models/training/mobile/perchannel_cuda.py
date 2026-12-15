import torch
import triton
import triton.language as tl
@triton.jit
def _conv_pc(
    X, W, B, LP, Y, CLIP, count,
    IH: tl.constexpr, IW: tl.constexpr, IC: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr, OC: tl.constexpr,
    KH: tl.constexpr, KW: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr,
    DH: tl.constexpr, DW: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
    DEPTHWISE: tl.constexpr, ZA: tl.constexpr, ZW: tl.constexpr, ZO: tl.constexpr,
    Q, SHIFT, LOW: tl.constexpr, HIGH: tl.constexpr,
    USE_LP: tl.constexpr, WRITE_CLIP: tl.constexpr, OUT_BLOCK: tl.constexpr, K_BLOCK: tl.constexpr,
):
    o = tl.program_id(0) * OUT_BLOCK + tl.arange(0, OUT_BLOCK)
    oc = o % OC
    ox = o // OC % OW
    oy = o // (OC * OW) % OH
    n = o // (OC * OW * OH)
    if DEPTHWISE:
        channels: tl.constexpr = 1
    else:
        channels: tl.constexpr = IC
    accum = tl.full((OUT_BLOCK, K_BLOCK), 0, tl.int32)
    for k0 in range(tl.cdiv(KH * KW * channels, K_BLOCK)):
        k = k0 * K_BLOCK + tl.arange(0, K_BLOCK)
        ky = k // (KW * channels)
        kx = k // channels % KW
        iy = (oy * SH - PH)[:, None] + ky[None, :] * DH
        ix = (ox * SW - PW)[:, None] + kx[None, :] * DW
        if DEPTHWISE:
            ic = oc[:, None]
            weight = k[None, :] * OC + oc[:, None]
        else:
            ic = (k % IC)[None, :]
            weight = oc[:, None] * (KH * KW * IC) + k[None, :]
        valid = (o[:, None] < count) & (k[None, :] < KH * KW * channels)
        af = tl.load(X + ((n[:, None] * IH + iy) * IW + ix) * IC + ic,
                     valid & (iy >= 0) & (iy < IH) & (ix >= 0) & (ix < IW), other=ZA)
        wf = tl.load(W + weight, valid, other=ZW)
        a, w = af.to(tl.int32) - ZA, wf.to(tl.int32) - ZW
        if USE_LP:
            mag = tl.load(LP + tl.abs(a) * 256 + tl.abs(w))
            prod = tl.where((a < 0) != (w < 0), -mag, mag)
        else:
            prod = a * w
        accum += prod
    v = tl.sum(accum, 1) + tl.load(B + oc, o < count, other=0)
    q = tl.load(Q + oc, o < count, other=0)
    shift = tl.load(SHIFT + oc, o < count, other=0)
    prod64 = (v.to(tl.int64) << tl.maximum(0, shift)) * q
    numerator = prod64 + tl.where(prod64 >= 0, 1 << 30, 1 - (1 << 30))
    high = tl.where(numerator >= 0, numerator >> 31, -((-numerator) >> 31))
    right = tl.maximum(0, -shift)
    mask = (1 << right) - 1
    result = (high >> right) + ((high & mask) > ((mask >> 1) + (high < 0))) + ZO
    tl.store(Y + o, tl.minimum(tl.maximum(result, LOW), HIGH), o < count)
    if WRITE_CLIP:
        tl.store(CLIP + o, tl.where(result < LOW, 1, tl.where(result > HIGH, 2, 0)), o < count)


def convolution_pc(x, w, b, table, shape, depthwise, quantization, lp, *, clip_status=False):
    out = torch.empty((shape[0], *shape[4:7]), dtype=torch.uint8, device=x.device)
    clipped = torch.empty_like(out) if clip_status else out
    effective_k = shape[7] * shape[8] * (1 if depthwise else shape[3])
    block_k = min(64, triton.next_power_of_2(effective_k))
    _conv_pc[(triton.cdiv(out.numel(), 16),)](
        x, w, b, table, out, clipped, out.numel(), *shape[1:], depthwise, *quantization,
        lp, clip_status, 16, block_k,
    )
    return (out, clipped) if clip_status else out



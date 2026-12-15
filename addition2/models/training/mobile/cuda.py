"""Tiled CUDA lookup and integer accumulation for uint8 SSD convolutions."""
import torch
import triton
import triton.language as tl


@triton.jit
def _conv(
    X, W, B, LP, Y, CLIP, count,
    IH: tl.constexpr, IW: tl.constexpr, IC: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr, OC: tl.constexpr,
    KH: tl.constexpr, KW: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr,
    DH: tl.constexpr, DW: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
    DEPTHWISE: tl.constexpr, ZA: tl.constexpr, ZW: tl.constexpr, ZO: tl.constexpr,
    Q: tl.constexpr, SHIFT: tl.constexpr, LOW: tl.constexpr, HIGH: tl.constexpr,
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
    prod64 = (v.to(tl.int64) << max(0, SHIFT)) * Q
    numerator = prod64 + tl.where(prod64 >= 0, 1 << 30, 1 - (1 << 30))
    high = tl.where(numerator >= 0, numerator >> 31, -((-numerator) >> 31))
    right: tl.constexpr = max(0, -SHIFT)
    mask: tl.constexpr = (1 << right) - 1
    result = (high >> right) + ((high & mask) > ((mask >> 1) + (high < 0))) + ZO
    tl.store(Y + o, tl.minimum(tl.maximum(result, LOW), HIGH), o < count)
    if WRITE_CLIP:
        tl.store(CLIP + o, tl.where(result < LOW, 1, tl.where(result > HIGH, 2, 0)), o < count)


def convolution(x, w, b, table, shape, depthwise, quantization, lp, *, clip_status=False):
    out = torch.empty((shape[0], *shape[4:7]), dtype=torch.uint8, device=x.device)
    clipped = torch.empty_like(out) if clip_status else out
    effective_k = shape[7] * shape[8] * (1 if depthwise else shape[3])
    block_k = min(64, triton.next_power_of_2(effective_k))
    _conv[(triton.cdiv(out.numel(), 16),)](
        x, w, b, table, out, clipped, out.numel(), *shape[1:], depthwise, *quantization,
        lp, clip_status, 16, block_k,
    )
    return (out, clipped) if clip_status else out


@triton.jit
def _conv_weight_grad(
    X, W, DY, SLOPE_LUT, DW,
    N: tl.constexpr, IH: tl.constexpr, IW: tl.constexpr, IC: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr, OC: tl.constexpr,
    KH: tl.constexpr, KW: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr,
    DH: tl.constexpr, DW_DIL: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
    DEPTHWISE: tl.constexpr, ZA: tl.constexpr, ZW: tl.constexpr, SX: tl.constexpr,
    K_TOTAL: tl.constexpr, P_TOTAL: tl.constexpr,
    OC_BLOCK: tl.constexpr, K_BLOCK: tl.constexpr, P_BLOCK: tl.constexpr,
):
    # Each program accumulates an output-channel/kernel-block gradient tile.
    pid_oc = tl.program_id(0)
    pid_k = tl.program_id(1)
    oc = pid_oc * OC_BLOCK + tl.arange(0, OC_BLOCK)
    k = pid_k * K_BLOCK + tl.arange(0, K_BLOCK)
    valid_oc = oc < OC
    valid_k = k < K_TOTAL
    if DEPTHWISE:
        channels: tl.constexpr = 1
        w_off = k[:, None] * OC + oc[None, :]
    else:
        channels: tl.constexpr = IC
        w_off = oc[None, :] * K_TOTAL + k[:, None]
    wf = tl.load(W + w_off, valid_k[:, None] & valid_oc[None, :], other=ZW).to(tl.int32) - ZW
    aw = tl.abs(wf)

    ky = k // (KW * channels)
    kx = k // channels % KW
    ic = k % channels

    acc = tl.zeros((K_BLOCK, OC_BLOCK), dtype=tl.float32)
    for p0 in range(0, P_TOTAL, P_BLOCK):
        p = p0 + tl.arange(0, P_BLOCK)
        valid_p = p < P_TOTAL
        ox = p % OW
        oy = p // OW % OH
        n = p // (OW * OH)
        dy = tl.load(DY + p[:, None] * OC + oc[None, :], valid_p[:, None] & valid_oc[None, :], other=0.0)
        iy = oy[:, None] * SH - PH + ky[None, :] * DH
        ix = ox[:, None] * SW - PW + kx[None, :] * DW_DIL
        if DEPTHWISE:
            # For depthwise convolution, OC_BLOCK=1 and pid_oc selects the channel.
            in_bounds = valid_p[:, None] & valid_k[None, :] & (iy >= 0) & (iy < IH) & (ix >= 0) & (ix < IW)
            af = tl.load(X + ((n[:, None] * IH + iy) * IW + ix) * IC + pid_oc, in_bounds, other=ZA)
        else:
            in_bounds = valid_p[:, None] & valid_k[None, :] & (iy >= 0) & (iy < IH) & (ix >= 0) & (ix < IW)
            af = tl.load(X + ((n[:, None] * IH + iy) * IW + ix) * IC + ic[None, :], in_bounds, other=ZA)
        a = af.to(tl.int32) - ZA
        ax = tl.abs(a)
        sx_sign = tl.where(a > 0, 1.0, tl.where(a < 0, -1.0, 0.0))
        # Broadcast input/kernel and kernel/output tiles for the LUT gradient lookup.
        # Tile the LUT slope computation to avoid a large 3-D intermediate.
        slope = tl.load(SLOPE_LUT + ax[:, :, None] * 256 + aw[None, :, :],
                        in_bounds[:, :, None] & valid_oc[None, None, :], other=0.0)
        signed_slope = sx_sign[:, :, None] * slope
        acc += tl.sum(signed_slope * dy[:, None, :], axis=0)

    dw = acc * SX
    tl.store(DW + w_off, dw, valid_k[:, None] & valid_oc[None, :])


def build_slope_table(table, radius):
    """Precompute the float32 symmetric weight-magnitude slope table [256,256]."""
    lp = table.reshape(256, 256).to(torch.float32)
    b = torch.arange(256, device=table.device)
    hi = (b + radius).clamp_max(255)
    lo = (b - radius).clamp_min(0)
    denom = (hi - lo).clamp_min(1).to(torch.float32)
    slope = (lp[:, hi] - lp[:, lo]) / denom[None, :]
    slope[:, 0] = lp[:, radius] / float(radius)
    return slope.contiguous()


def conv_weight_grad(x, w, dy, slope_table, shape, depthwise, za, zw, sx):
    """Compute convolution weight gradients using real LP-LUT local differences."""
    n, ih, iw, ic, oh, ow, oc, kh, kw, sh, sw, dh, dw_dil, ph, pw = shape
    k_total = kh * kw * (1 if depthwise else ic)
    p_total = n * oh * ow
    dw_out = torch.empty_like(w, dtype=torch.float32)
    oc_block = 1 if depthwise else min(16, triton.next_power_of_2(oc))
    k_block = min(16, triton.next_power_of_2(k_total))
    p_block = 32
    grid = (triton.cdiv(oc, oc_block), triton.cdiv(k_total, k_block))
    _conv_weight_grad[grid](
        x.contiguous(), w.contiguous(), dy.contiguous(), slope_table, dw_out,
        n, ih, iw, ic, oh, ow, oc, kh, kw, sh, sw, dh, dw_dil, ph, pw,
        depthwise, za, zw, float(sx), k_total, p_total,
        oc_block, k_block, p_block,
    )
    return dw_out

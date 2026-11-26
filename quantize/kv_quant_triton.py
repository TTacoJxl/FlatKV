"""Fused Triton kernel for the 2-bit K/V fake quantizer used at eval time.

Replaces UniformAffineQuantizer.forward (per_token / lac branch) as called by
QuantMatMul.quant_x2 / QuantMatMul_OV.quant_x2:

    x.reshape(1, 8, -1, 32) -> per group of 32 consecutive values:
        xmax = 2nd largest, xmin = 2nd smallest        (torch.sort, k = kmin = 2)
        scale = clamp((xmax - xmin) / (2^b - 1), 1e-5, 1e4)
        zp    = round(clamp(-xmin / scale, -1e4, 1e4))
        q     = clamp(round(x.float() / scale).half() + zp, 0, 2^b - 1)
        out   = (q - zp) * scale

The reference runs ~20 separate PyTorch kernels (including a full sort) per
call. This kernel does the same in one launch and reproduces PyTorch's fp16
semantics op by op (fp32 opmath + one fp16 rounding per op, `half / scalar`
as multiplication by the fp32 reciprocal, IEEE division for tensor / tensor,
round-half-to-even), so the output is bit-identical to the reference.
"""
import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from quantize.const import CLIPMAX, CLIPMIN

GROUP = 32


@triton.jit
def _kv_fake_quant_kernel(x_ptr, out_ptr, n_groups, inv_qrange, clip_min, clip_max, qmax,
                          GROUPS_PER_PROG: tl.constexpr, G: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * GROUPS_PER_PROG + tl.arange(0, GROUPS_PER_PROG)
    cols = tl.arange(0, G)
    row_ok = rows < n_groups
    offs = rows[:, None] * G + cols[None, :]
    mask = row_ok[:, None]
    xh = tl.load(x_ptr + offs, mask=mask, other=0.0)
    x = xh.to(tl.float32)  # exact

    # 2nd largest / 2nd smallest (with ties, == largest / smallest), as torch.sort[..., 1] / [..., 30]
    m1 = tl.max(x, axis=1)
    c1 = tl.sum((x == m1[:, None]).to(tl.int32), axis=1)
    m2 = tl.max(tl.where(x < m1[:, None], x, float("-inf")), axis=1)
    xmax = tl.where(c1 >= 2, m1, m2)
    n1 = tl.min(x, axis=1)
    d1 = tl.sum((x == n1[:, None]).to(tl.int32), axis=1)
    n2 = tl.min(tl.where(x > n1[:, None], x, float("inf")), axis=1)
    xmin = tl.where(d1 >= 2, n1, n2)

    # range = xmax - xmin (half); scale = range / qrange -> half * fp32 reciprocal
    rng = (xmax - xmin).to(tl.float16).to(tl.float32)
    scale = (rng * inv_qrange).to(tl.float16).to(tl.float32)
    scale = tl.minimum(tl.maximum(scale, clip_min), clip_max).to(tl.float16).to(tl.float32)
    # zero point = round(clamp(-xmin / scale))
    zp = libdevice.div_rn(-xmin, scale).to(tl.float16).to(tl.float32)
    zp = tl.minimum(tl.maximum(zp, -clip_max), clip_max).to(tl.float16).to(tl.float32)
    zp = libdevice.rint(zp).to(tl.float16).to(tl.float32)

    # fake quant
    t = libdevice.div_rn(x, scale[:, None])                  # x.float() / scale (fp32)
    r = libdevice.rint(t)
    t = (r - t) + t                                          # round_ste
    q = t.to(tl.float16).to(tl.float32)                      # .half()
    q = (q + zp[:, None]).to(tl.float16).to(tl.float32)      # .add(zp)
    q = tl.minimum(tl.maximum(q, 0.0), qmax).to(tl.float16).to(tl.float32)  # clamp(qmin, qmax)
    q = (q - zp[:, None]).to(tl.float16).to(tl.float32)      # .sub(zp)
    out = (q * scale[:, None]).to(tl.float16)                # .mul(scale)
    tl.store(out_ptr + offs, out, mask=mask)


def fused_supported(quantizer) -> bool:
    """True when `quantizer` (a UniformAffineQuantizer) takes exactly the code path
    this kernel reproduces."""
    q = quantizer
    return (q.n_bits < 16 and getattr(q, "enable", True)
            and not hasattr(q, "smooth_scales") and q.let_s is None
            and q.metric != "fix0to1" and q.dynamic_method == "per_token"
            and q.rotate is None and not q.swc and not q.lwc and bool(q.lac)
            and not q.symmetric and q.qmin == 0 and q.deficiency == 0)


def kv_fake_quant(x: torch.Tensor, quantizer, groups_per_prog: int = 64) -> torch.Tensor:
    """Bit-exact fused replacement of `quantizer(x)` for fp16 K/V of shape (1, 8, n, 128)."""
    assert x.dtype == torch.float16 and x.is_cuda
    xc = x.contiguous()
    n = xc.numel()
    assert n % GROUP == 0
    n_groups = n // GROUP
    out = torch.empty_like(xc)
    qrange = 2 ** quantizer.n_bits - 1
    inv_qrange = float(np.float32(1.0) / np.float32(qrange))
    grid = (triton.cdiv(n_groups, groups_per_prog),)
    _kv_fake_quant_kernel[grid](xc, out, n_groups, inv_qrange, float(np.float32(CLIPMIN)),
                                float(np.float32(CLIPMAX)), float(quantizer.qmax),
                                GROUPS_PER_PROG=groups_per_prog, G=GROUP)
    return out.reshape(1, 8, -1, 128)

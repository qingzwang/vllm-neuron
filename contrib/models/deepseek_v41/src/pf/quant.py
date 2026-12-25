# SPDX-License-Identifier: Apache-2.0
"""The model's activation quantization as torch operations: block scales from exponent bits, rounding to nearest even by
torch.round on an exact power-of-two grid. No FP8 dtypes and no divides, which the compiler lowers badly. Computed in
fp32, returned as bf16, which holds every result exactly."""

import torch

_EXP = 0x7F800000
_MANT = 0x007FFFFF


def _bits(x):
    return x.view(torch.int32)


def _f(b):
    return b.view(torch.float32)


def _pow2_of(x):
    """2^floor(log2|x|) for normal |x| (exponent bits only), as fp32."""
    return _f(_bits(x) & _EXP)


def _inv_pow2_of(x):
    """2^-floor(log2|x|) for normal |x|: exponent field 254 - e (integer ops on multiples of 2^23: exact even if the
    engine runs int32 through fp32)."""
    return _f(torch.full_like(_bits(x), 254 << 23) - (_bits(x) & _EXP))


def _rne_grid(v, mbits, min_exp):
    """Round v (fp32) to nearest-even on a float grid with `mbits` mantissa bits and minimum (normal) exponent
    min_exp (subnormal step 2^(min_exp - mbits)). No clamp."""
    a = v.abs().clamp_min(2.0 ** min_exp)
    q = _pow2_of(a)  # 2^e, e >= min_exp
    iq = _inv_pow2_of(a)
    # (v * iq) in [1, 2) before the 2^mbits scale and the products in this order: no overflow / subnormal
    # intermediate even at min_exp -126 (bf16)
    return (torch.round((v * iq) * 2.0 ** mbits) * q) * 2.0 ** -mbits


def _bf16_mul(a, b):
    """a * b for fp32 a, b whose values and product are exact in bf16, computed as a bf16 multiply: the device
    compiler then cannot fold a trailing f32 -> bf16 convert into a consumer matmul (it otherwise runs the GEMM in
    fp32: 40x slower)."""
    return a.to(torch.bfloat16) * b.to(torch.bfloat16)


def _block(x, block):
    return x.float().unflatten(-1, (-1, block))


def act_quant_fq(x, block=32):
    """The reference's act_quant: e4m3fn (max 448) with power-of-two block scales."""
    xf = _block(x, block)
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    # s = 2^ceil(log2(amax / 448)): amax = m 2^E -> 2^(E-8) if m <= 1.75 else 2^(E-7)
    le = (_bits(amax) & _MANT) <= 0x600000
    s = _pow2_of(amax) * torch.where(le, 2.0 ** -8, 2.0 ** -7)
    inv_s = _inv_pow2_of(amax) * torch.where(le, 2.0 ** 8, 2.0 ** 7)
    v = (xf * inv_s).clamp(-448.0, 448.0)
    q = _rne_grid(v, 3, -6).clamp(-448.0, 448.0)
    return _bf16_mul(q, s.expand_as(q)).flatten(-2)


def fp4_fq(x, block=32):
    """The reference's fp4_act_quant with power-of-two scales: e2m1 (max 6), s = 2^ceil(log2(amax/6))."""
    xf = _block(x, block)
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(6 * 2.0 ** -126)
    le = (_bits(amax) & _MANT) <= 0x400000  # m <= 1.5
    s = _pow2_of(amax) * torch.where(le, 2.0 ** -2, 2.0 ** -1)
    inv_s = _inv_pow2_of(amax) * torch.where(le, 2.0 ** 2, 2.0 ** 1)
    v = (xf * inv_s).clamp(-6.0, 6.0)
    q = _rne_grid(v, 1, 0)
    return _bf16_mul(q, s.expand_as(q)).flatten(-2)


def fp4_e4m3_fq(x, block=16):
    """The reference's fp4_act_quant with e4m3fn scales: s = e4m3fn(amax / 6) (not a power of two; the
    divide by 6 becomes a reciprocal multiply: differs only if amax / 6 is an exact e4m3 rounding tie). The e2m1
    rounding of x / s is decided exactly by comparing |x| with the grid midpoints times s (exact in fp32)."""
    xf = _block(x, block)
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(6 * 2.0 ** -9)
    s = _rne_grid(amax * (1.0 / 6.0), 3, -6)
    a = xf.abs()
    grid = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    q = torch.zeros_like(a)
    for k in range(7):
        m = (grid[k] + grid[k + 1]) * 0.5 * s
        up = (a > m) | ((a == m) & ((k + 1) % 2 == 0))
        q = q + torch.where(up, grid[k + 1] - grid[k], 0.0)
    q = torch.copysign(q, xf)
    return _bf16_mul(q, s.expand_as(q)).flatten(-2)

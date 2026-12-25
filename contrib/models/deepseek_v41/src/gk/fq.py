# SPDX-License-Identifier: Apache-2.0
"""Helpers on token rows: RMSNorm, interleaved RoPE tail, and bit-exact emulation of the
reference's fake quantization (inference/kernel.py act_quant / fp4_act_quant with inplace=True).

All tiles are SBUF ``[R, D]`` (rows on partitions, features on the free axis, R <= 128). Trn2 has only the legacy
E4M3 (max 240) and no FP4, so:

* e4m3fn rounding (max 448): ``cast_e4m3(v)`` is RNE and equals e4m3fn on ``|v| < 240``; above it the value is
  rounded as ``2 * cast_e4m3(v / 2)``, which lands on the e4m3fn grid of [240, 448] exactly.
* e2m1 rounding: RNE to one mantissa bit via the fp32 bit pattern (``a >= 1``), and ``rne1(a + 1) - 1`` for
  ``a < 1`` (the e2m1 subnormal step 0.5).
* ue8m0 scales: ``2^ceil(log2(y))`` from the bits (``(bits + 0x7FFFFF) & 0x7F800000``), inverse exact.
"""

import nki.isa as nisa
import nki.language as nl

F32 = nl.float32
I32 = nl.int32


def _sb(shape, dtype=F32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def load_row_bcast(src_1d: nl.NkiTensor, R: int, D: int, dtype=F32):
    """A [D] (or [1, D]) HBM vector replicated on R partitions -> SBUF [R, D]."""
    t = _sb((R, D), dtype)
    nisa.dma_copy(dst=t, src=src_1d.ap(pattern=[[0, R], [1, D]], offset=0), dge_mode=nisa.dge_mode.none)
    return t


def rmsnorm_rows(x: nl.NkiTensor, w: nl.NkiTensor, eps: float, out_dtype=nl.bfloat16, out=None):
    """x [R, D] (any float) -> w * x * rsqrt(mean(x^2) + eps), fp32 math, rounded once to out_dtype.
    ``w``: SBUF [R, D] fp32 (load_row_bcast). ``out``: an [R, D] SBUF view to write instead of a new tile."""
    R, D = x.shape
    sq = _sb((R, D))
    ss = _sb((R, 1))
    nisa.activation(dst=sq, op=nl.square, data=x, reduce_op=nl.add, reduce_res=ss)
    nisa.tensor_scalar(dst=ss, data=ss, op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=eps)
    nisa.activation(dst=ss, op=nl.rsqrt, data=ss)
    y = _sb((R, D), out_dtype) if out is None else out
    nisa.scalar_tensor_tensor(dst=y, data=x, op0=nl.multiply, operand0=ss, op1=nl.multiply, operand1=w)
    return y


def rmsnorm_spread(x: nl.NkiTensor, w: nl.NkiTensor, eps: float, dtype=nl.bfloat16):
    """rmsnorm_rows of ONE row whose D elements are spread over the partitions, x and w [P, D / P]: the squares are
    summed on each partition and the partitions' sums on the PE. The work of a row is then D / P elements deep, not D."""
    P, n = x.shape
    part, total = _sb((P, 1)), nl.ndarray((P, 1), dtype=F32, buffer=nl.psum)
    nisa.activation(dst=_sb((P, n)), op=nl.square, data=x, reduce_op=nl.add, reduce_res=part)
    ones = _sb((P, P))
    nisa.memset(dst=ones, value=1.0)
    nisa.nc_matmul(dst=total, stationary=ones, moving=part)
    r = _sb((P, 1))
    nisa.tensor_scalar(dst=r, data=total, op0=nl.multiply, operand0=1.0 / (P * n), op1=nl.add, operand1=eps)
    nisa.activation(dst=r, op=nl.rsqrt, data=r)
    y = _sb((P, n), dtype)
    nisa.scalar_tensor_tensor(dst=y, data=x, op0=nl.multiply, operand0=r, op1=nl.multiply, operand1=w)
    return y


def fp8_scale_spread(x: nl.NkiTensor, largest: float):
    """(scale, 1 / scale) [P, 1] of one row spread over the partitions: its largest magnitude maps to ``largest``."""
    P, _ = x.shape
    hi, lo, turned, top = _sb((P, 1)), _sb((P, 1)), _sb((1, P)), _sb((1, 1))
    nisa.tensor_reduce(dst=hi, op=nl.maximum, data=x, axis=1)
    nisa.tensor_reduce(dst=lo, op=nl.minimum, data=x, axis=1)
    nisa.scalar_tensor_tensor(dst=hi, data=lo, op0=nl.multiply, operand0=-1.0, op1=nl.maximum, operand1=hi)
    ps = nl.ndarray((1, P), dtype=F32, buffer=nl.psum)
    nisa.nc_transpose(dst=ps, data=hi)
    nisa.tensor_copy(dst=turned, src=ps)
    nisa.tensor_reduce(dst=top, op=nl.maximum, data=turned, axis=1)
    one, spread = _sb((1, P)), nl.ndarray((P, 1), dtype=F32, buffer=nl.psum)
    nisa.memset(dst=one, value=1.0)
    nisa.nc_matmul(dst=spread, stationary=one, moving=top)
    scale, inverse = _sb((P, 1)), _sb((P, 1))
    nisa.tensor_scalar(dst=scale, data=spread, op0=nl.maximum, operand0=1e-12, op1=nl.multiply, operand1=1.0 / largest)
    nisa.reciprocal(dst=inverse, data=scale)
    return scale, inverse


def rope_tail(x: nl.NkiTensor, cos: nl.NkiTensor, sin: nl.NkiTensor, rope_dim: int, inverse: bool = False,
              out=None):
    """Rotate the last ``rope_dim`` features of every head of x [R, G, D] (or [R, D]) in adjacent pairs:
    (a, b) -> (a c - b s, a s + b c) (inverse: s -> -s). cos/sin SBUF [R, rope_dim/2] fp32. fp32 math, written
    back in x's dtype (as apply_rotary_emb's copy_). In place unless ``out``."""
    if len(x.shape) == 2:
        R, D = x.shape
        x3 = x.reshape((R, 1, D))
    else:
        x3 = x
    R, G, D = x3.shape
    h = rope_dim // 2
    o3 = x3 if out is None else (out.reshape((R, G, D)) if len(out.shape) == 2 else out)
    tail = x3[0:R, 0:G, D - rope_dim:D].reshape((R, G, h, 2))
    if len(cos.shape) == 3:
        c3, s3 = cos, sin
    else:
        c3 = cos.reshape((R, 1, h)).broadcast(1, G)
        s3 = sin.reshape((R, 1, h)).broadcast(1, G)
    av, bv = tail[0:R, 0:G, 0:h, 0], tail[0:R, 0:G, 0:h, 1]
    ac, bs, as_, bc = (_sb((R, G, h)) for _ in range(4))
    nisa.tensor_tensor(dst=ac, data1=av, data2=c3, op=nl.multiply)
    nisa.tensor_tensor(dst=bs, data1=bv, data2=s3, op=nl.multiply)
    nisa.tensor_tensor(dst=as_, data1=av, data2=s3, op=nl.multiply)
    nisa.tensor_tensor(dst=bc, data1=bv, data2=c3, op=nl.multiply)
    if o3 is not x3:
        nisa.tensor_copy(dst=o3[0:R, 0:G, 0:D - rope_dim], src=x3[0:R, 0:G, 0:D - rope_dim])
    ot = o3[0:R, 0:G, D - rope_dim:D].reshape((R, G, h, 2))
    nisa.tensor_tensor(dst=ot[0:R, 0:G, 0:h, 0], data1=ac, data2=bs, op=nl.add if inverse else nl.subtract)
    nisa.tensor_tensor(dst=ot[0:R, 0:G, 0:h, 1], data1=bc, data2=as_, op=nl.subtract if inverse else nl.add)
    return o3 if len(x.shape) == 3 else o3.reshape((R, D))


def _pow2_ceil_and_inv(y: nl.NkiTensor):
    """y > 0 fp32 [R, n, 1] (normal) -> (2^ceil(log2 y), 2^-ceil(log2 y)) fp32, exact. The engines run int32 add
    through fp32, so only bitwise ops touch the bit pattern: s = 2^floor * (2 if mantissa != 0 else 1)."""
    shp = y.shape
    s = _sb(shp)
    nisa.tensor_scalar(dst=s.view(I32), data=y.view(I32), op0=nl.bitwise_and, operand0=0x7F800000)
    man = _sb(shp, I32)
    nisa.tensor_scalar(dst=man, data=y.view(I32), op0=nl.bitwise_and, operand0=0x7FFFFF)
    nz = _sb(shp)
    nisa.tensor_scalar(dst=nz, data=man, op0=nl.greater, operand0=0.0, op1=nl.add, operand1=1.0)  # 1 or 2
    nisa.tensor_tensor(dst=s, data1=s, data2=nz, op=nl.multiply)
    inv = _sb(shp)
    nisa.reciprocal(dst=inv, data=s)  # exact for a power of two
    return s, inv


def _round_e4m3fn(v: nl.NkiTensor, out: nl.NkiTensor):
    """out = RNE of v onto the e4m3fn grid (|v| <= 448), fp32. v fp32 [R, ...]."""
    shp = v.shape
    lo = _sb(shp)
    nisa.tensor_scalar(dst=lo, data=v, op0=nl.minimum, operand0=239.0, op1=nl.maximum, operand1=-239.0)
    q8 = _sb(shp, nl.float8_e4m3)
    nisa.tensor_copy(dst=q8, src=lo)
    qlo = _sb(shp)
    nisa.tensor_copy(dst=qlo, src=q8)
    hi = _sb(shp)
    nisa.tensor_scalar(dst=hi, data=v, op0=nl.multiply, operand0=0.5)
    nisa.tensor_copy(dst=q8, src=hi)
    qhi = _sb(shp)
    nisa.tensor_copy(dst=qhi, src=q8)
    nisa.tensor_scalar(dst=qhi, data=qhi, op0=nl.multiply, operand0=2.0)
    m = _sb(shp)  # 1.0 where |v| < 240
    nisa.activation(dst=m, op=nl.abs, data=v)
    nisa.tensor_scalar(dst=m, data=m, op0=nl.less, operand0=240.0)
    # out = qhi + m * (qlo - qhi)
    nisa.tensor_tensor(dst=qlo, data1=qlo, data2=qhi, op=nl.subtract)
    nisa.tensor_tensor(dst=qlo, data1=qlo, data2=m, op=nl.multiply)
    nisa.tensor_tensor(dst=out, data1=qlo, data2=qhi, op=nl.add)


def fq_fp8_block(x: nl.NkiTensor, block: int = 32, out_dtype=nl.bfloat16, out=None):
    """act_quant(x, block, 'ue8m0', inplace=True): per-``block`` amax (min 1e-4), s = 2^ceil(log2(amax/448)),
    y = e4m3fn(x/s) * s. x [R, D] -> [R, D] out_dtype.
    |x/s| <= 448, so v/2 fits trn2 E4M3 (max 240) and y = cast_e4m3(x / (2 s)) * 2 s, which is the e4m3fn grid exactly
    for |x/s| >= 2^-5 (below that it rounds to multiples of 2^-8 instead of 2^-9 of s: negligible, < 1e-4 of amax)."""
    R, D = x.shape
    nb = D // block
    xv = x.reshape((R, nb, block))
    amax = _sb((R, nb, 1))
    ab = _sb((R, nb, block))  # (a signed abs_max TensorReduce is not a valid Trn2 op: NCC_IBIR533)
    nisa.activation(dst=ab, op=nl.abs, data=xv)
    nisa.tensor_reduce(dst=amax, op=nl.maximum, data=ab, axis=2, keepdims=True)
    nisa.tensor_scalar(dst=amax, data=amax, op0=nl.maximum, operand0=1e-4, op1=nl.multiply, operand1=1.0 / 448.0)
    s, inv = _pow2_ceil_and_inv(amax)
    nisa.tensor_scalar(dst=inv, data=inv, op0=nl.multiply, operand0=0.5)
    nisa.tensor_scalar(dst=s, data=s, op0=nl.multiply, operand0=2.0)
    q8 = _sb((R, nb, block), nl.float8_e4m3)
    nisa.tensor_tensor(dst=q8, data1=xv, data2=inv.broadcast(2, block), op=nl.multiply)
    y = _sb((R, D), out_dtype) if out is None else out
    nisa.tensor_tensor(dst=y.reshape((R, nb, block)), data1=q8, data2=s.broadcast(2, block), op=nl.multiply)
    return y


def _round_e2m1_abs(a: nl.NkiTensor, out: nl.NkiTensor):
    """out = RNE of a (0 <= a <= 6) onto {0, .5, 1, 1.5, 2, 3, 4, 6}, fp32, by fp32 magic-number rounding:
    (a + 2^k) - 2^k rounds to the step 2^(k-23): k = 22 below 2 (step .5), 23 on [2, 4) (step 1), 24 on [4, 6]."""
    shp = a.shape
    r05 = _sb(shp)
    nisa.tensor_scalar(dst=r05, data=a, op0=nl.add, operand0=float(2 ** 22), op1=nl.subtract, operand1=float(2 ** 22))
    r1 = _sb(shp)
    nisa.tensor_scalar(dst=r1, data=a, op0=nl.add, operand0=float(2 ** 23), op1=nl.subtract, operand1=float(2 ** 23))
    r2 = _sb(shp)
    nisa.tensor_scalar(dst=r2, data=a, op0=nl.add, operand0=float(2 ** 24), op1=nl.subtract, operand1=float(2 ** 24))
    m = _sb(shp)
    # r = r2 + [a < 4] (r1 - r2); r = r + [a < 2] (r05 - r)
    nisa.tensor_scalar(dst=m, data=a, op0=nl.less, operand0=4.0)
    nisa.tensor_tensor(dst=r1, data1=r1, data2=r2, op=nl.subtract)
    nisa.tensor_tensor(dst=r1, data1=r1, data2=m, op=nl.multiply)
    nisa.tensor_tensor(dst=r2, data1=r2, data2=r1, op=nl.add)
    nisa.tensor_scalar(dst=m, data=a, op0=nl.less, operand0=2.0)
    nisa.tensor_tensor(dst=r05, data1=r05, data2=r2, op=nl.subtract)
    nisa.tensor_tensor(dst=r05, data1=r05, data2=m, op=nl.multiply)
    nisa.tensor_tensor(dst=out, data1=r2, data2=r05, op=nl.add)


def fq_fp4_block(x: nl.NkiTensor, block: int, e4m3_scale: bool, out_dtype=nl.bfloat16):
    """fp4_act_quant(x, block, inplace=True, scale_dtype=e4m3fn if e4m3_scale else e8m0) -> [R, D] out_dtype.
    e4m3 scale: amax min 6*2^-9, s = e4m3fn(amax / 6); ue8m0: amax min 6*2^-126, s = 2^ceil(log2(amax * (1/6)))."""
    R, D = x.shape
    nb = D // block
    xf = _sb((R, nb, block))
    nisa.tensor_copy(dst=xf.reshape((R, D)), src=x)
    ab = _sb((R, nb, block))
    nisa.activation(dst=ab, op=nl.abs, data=xf)
    amax = _sb((R, nb, 1))
    nisa.tensor_reduce(dst=amax, op=nl.maximum, data=ab, axis=2, keepdims=True)
    v = _sb((R, nb, block))
    if e4m3_scale:
        # no divide on the engines: x / 6 and x / s become multiplies by reciprocals (can differ from the
        # reference's true division by 1 ulp, i.e. only at exact rounding ties)
        nisa.tensor_scalar(dst=amax, data=amax, op0=nl.maximum, operand0=6.0 * 2.0 ** -9, op1=nl.multiply,
                           operand1=float(1.0 / 6.0))
        s = _sb((R, nb, 1))
        _round_e4m3fn(amax, s)
        rs = _sb((R, nb, 1))
        nisa.reciprocal(dst=rs, data=s)
        nisa.tensor_tensor(dst=v, data1=xf, data2=rs.broadcast(2, block), op=nl.multiply)
    else:
        nisa.tensor_scalar(dst=amax, data=amax, op0=nl.maximum, operand0=6.0 * 2.0 ** -126, op1=nl.multiply,
                           operand1=float(1.0 / 6.0))
        s, inv = _pow2_ceil_and_inv(amax)
        nisa.tensor_tensor(dst=v, data1=xf, data2=inv.broadcast(2, block), op=nl.multiply)
    nisa.tensor_scalar(dst=v, data=v, op0=nl.minimum, operand0=6.0, op1=nl.maximum, operand1=-6.0)
    a = _sb((R, nb, block))
    nisa.activation(dst=a, op=nl.abs, data=v)
    r = _sb((R, nb, block))
    _round_e2m1_abs(a, r)
    # restore the sign: r_bits | (v_bits & 0x80000000)
    sg = _sb((R, nb, block), I32)
    nisa.tensor_scalar(dst=sg, data=v.view(I32), op0=nl.bitwise_and, operand0=-2147483648)
    nisa.tensor_tensor(dst=r.view(I32), data1=r.view(I32), data2=sg, op=nl.bitwise_or)
    y = _sb((R, D), out_dtype)
    nisa.tensor_tensor(dst=y.reshape((R, nb, block)), data1=r, data2=s.broadcast(2, block), op=nl.multiply)
    return y


def fq_fp8_block_wide(x: nl.NkiTensor, P: int, block: int = 32, out_dtype=nl.bfloat16, src=None, dst=None):
    """fq_fp8_block of a few-row tile x [R, D] on P partitions (perf: Vector/Scalar cost is per element per
    partition): an SBUF->SBUF DMA spreads each row over P/R partitions (F = R D / P contiguous columns each, whole
    blocks), the same per-block ops run there, a second DMA writes the result back as [R, D] (bit-identical: blocks
    never straddle partitions). src / dst: (base SBUF tensor, partition stride, element offset) of x / the output in
    storage terms (default: x is a whole tensor; the output a new [R, D] tile)."""
    R, D = x.shape
    F = R * D // P
    if R * D % P or D % F or F % block:
        y = fq_fp8_block(x, block, out_dtype)
        if dst is not None:
            nisa.tensor_copy(dst=dst[3], src=y)
        return y
    sb_, sp, so = src if src is not None else (x, D, 0)
    # SBUF partitions cannot be remapped by one SBUF->SBUF DMA: bounce through a private HBM scratch
    hb = nl.ndarray((R, D), dtype=x.dtype, buffer=nl.private_hbm)
    nisa.dma_copy(dst=hb, src=sb_.ap(pattern=[[sp, R], [1, D]], offset=so), dge_mode=nisa.dge_mode.none)
    y = _sb((P, F), x.dtype)
    nisa.dma_copy(dst=y, src=hb.ap(pattern=[[F, P], [1, F]], offset=0), dge_mode=nisa.dge_mode.none)
    q = fq_fp8_block(y, block, out_dtype)
    hq = nl.ndarray((P, F), dtype=out_dtype, buffer=nl.private_hbm)
    nisa.dma_copy(dst=hq, src=q, dge_mode=nisa.dge_mode.none)
    if dst is None:
        o = _sb((R, D), out_dtype)
        db, dp, do = o, D, 0
    else:
        db, dp, do, o = dst
    nisa.dma_copy(dst=db.ap(pattern=[[dp, R], [1, D]], offset=do), src=hq.ap(pattern=[[D, R], [1, D]], offset=0),
                  dge_mode=nisa.dge_mode.none)
    return o


def fq_fp4_block_wide(x: nl.NkiTensor, P: int, block: int, e4m3_scale: bool, out_dtype=nl.bfloat16):
    """fq_fp4_block of a few-row tile x [R, D] on P partitions (as fq_fp8_block_wide: each row spread over P / R
    partitions of F = R D / P contiguous columns = whole blocks, through a private-HBM bounce; the same per-block ops;
    bit-identical because a block never straddles partitions)."""
    R, D = x.shape
    F = R * D // P
    if R * D % P or D % F or F % block:
        return fq_fp4_block(x, block, e4m3_scale, out_dtype)
    hb = nl.ndarray((R, D), dtype=x.dtype, buffer=nl.private_hbm)
    nisa.dma_copy(dst=hb, src=x, dge_mode=nisa.dge_mode.none)
    y = _sb((P, F), x.dtype)
    nisa.dma_copy(dst=y, src=hb.ap(pattern=[[F, P], [1, F]], offset=0), dge_mode=nisa.dge_mode.none)
    q = fq_fp4_block(y, block, e4m3_scale, out_dtype)
    hq = nl.ndarray((P, F), dtype=out_dtype, buffer=nl.private_hbm)
    nisa.dma_copy(dst=hq, src=q, dge_mode=nisa.dge_mode.none)
    o = _sb((R, D), out_dtype)
    nisa.dma_copy(dst=o, src=hq.ap(pattern=[[D, R], [1, D]], offset=0), dge_mode=nisa.dge_mode.none)
    return o

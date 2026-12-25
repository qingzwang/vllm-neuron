# SPDX-License-Identifier: Apache-2.0
"""The prefill's Engram rows: gk/engram_kernel.py for a whole chunk.

engram_rows_kernel -> [n, 2 * 24 * 264] bf16: for every token row and hash the table row's 256 E4M3 codes and 8 exponents as
small integers, zeros if another rank holds it. The caller's reduce-scatter over all ranks gives each rank its rows. Program
p does the tiles of 128 rows p, p + 2, ...
engram_decode_kernel: [N, 264] of those integers -> [N, 256] bf16 values.
The inputs are those of the decode (gk/engram_tables.py)."""

import nki
import nki.isa as nisa
import nki.language as nl

from deepseek_v41_neuron.pf.kernels.lnc import sync_inputs

P = 128
NS, NLIMB = 4, 9
NCOL = 24
D = 256
SD = 8
RW = D + SD  # 264
F = 2 * NCOL * RW  # 12672: a row's both layers
_DMA = {"dge_mode": nisa.dge_mode.none}


def _sb(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _tt(dst, a, b, op):
    nisa.tensor_tensor(dst=dst, data1=a, data2=b, op=op)
    return dst


def _modp(a, Pt, Ip, tmp):
    """engram_kernel._modp with caller buffers tmp = (af fp32, q i32, r i32, z i32 (zeros), m i32) of a's shape."""
    af, q, r, z, m = tmp
    nisa.tensor_copy(dst=af, src=a)
    nisa.tensor_tensor(dst=af, data1=af, data2=Ip, op=nl.multiply)
    nisa.tensor_copy(dst=q, src=af)
    _tt(q, q, Pt, nl.multiply)
    _tt(r, a, q, nl.subtract)  # in (-p, 2p)
    _tt(m, r, z, nl.less)
    _tt(m, m, Pt, nl.multiply)
    _tt(r, r, m, nl.add)
    _tt(m, r, Pt, nl.greater_equal)
    _tt(m, m, Pt, nl.multiply)
    _tt(r, r, m, nl.subtract)
    return r


def _modp_bufs(shp):
    z = _sb(shp, nl.int32)
    nisa.memset(dst=z, value=0)
    return (_sb(shp), _sb(shp, nl.int32), _sb(shp, nl.int32), z, _sb(shp, nl.int32))


@nki.jit
def engram_rows_kernel(win, limb0, limb1, cc, pc, oc, ic, sfirst, sheld, wt0, st0, wt1, st1):
    nb = win.shape[0]
    NT = nb // P
    assert nb % (2 * P) == 0
    sync_inputs(win)
    out = nl.ndarray((nb, F), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="eg_rows_out")
    nisa.core_barrier(out, (0, 1))  # entry: both programs reach the kernel before either writes the output
    prg = nl.program_id(0)
    # ---- per-call constants (engram_kernel.hash_columns / gather_masked loads, hoisted)
    C = _sb((P, 2, NCOL, NLIMB), nl.int32)
    nisa.dma_copy(dst=C, src=cc, **_DMA)
    Pk = _sb((P, 2, NCOL), nl.int32)
    nisa.dma_copy(dst=Pk, src=pc, **_DMA)
    Ok = _sb((P, 2, NCOL), nl.int32)
    nisa.dma_copy(dst=Ok, src=oc, **_DMA)
    Ik = _sb((P, 2, NCOL))
    nisa.dma_copy(dst=Ik, src=ic, **_DMA)
    PB = _sb((P, 2, NCOL, NLIMB), nl.int32)
    IB = _sb((P, 2, NCOL, NLIMB))
    for k in range(NLIMB):
        nisa.tensor_copy(dst=PB[0:P, 0:2, 0:NCOL, k], src=Pk)
        nisa.tensor_copy(dst=IB[0:P, 0:2, 0:NCOL, k], src=Ik)
    fi = _sb((P, 2, NCOL), nl.int32)
    nisa.dma_copy(dst=fi, src=sfirst, **_DMA)
    he = _sb((P, 2, NCOL), nl.int32)
    nisa.dma_copy(dst=he, src=sheld, **_DMA)
    zero = _sb((P, 2, NCOL), nl.int32)
    nisa.memset(dst=zero, value=0)
    limbs = (limb0, limb1)
    tables = ((wt0, st0), (wt1, st1))
    # ---- per-tile buffers (allocated once, rewritten every tile)
    w = _sb((P, NS), nl.int32)
    wu = _sb((P, NS), nl.uint32)
    g8 = [_sb((P, NS * NLIMB), nl.uint8) for _ in range(NS)]
    G = [_sb((P, NLIMB), nl.int32) for _ in range(NS)]
    xn = [_sb((P, NLIMB), nl.int32) for _ in range(NS - 1)]
    XB = _sb((P, 2, NCOL, NLIMB), nl.int32)
    T = _sb((P, 2, NCOL, NLIMB), nl.int32)
    mb4 = _modp_bufs((P, 2, NCOL, NLIMB))
    S = _sb((P, 2, NCOL), nl.int32)
    mb3 = _modp_bufs((P, 2, NCOL))
    ids = _sb((P, 2, NCOL), nl.int32)
    loc = _sb((P, 2, NCOL), nl.int32)
    ge = _sb((P, 2, NCOL), nl.int32)
    lt = _sb((P, 2, NCOL), nl.int32)
    inr = _sb((P, 2, NCOL), nl.int32)
    lu = _sb((P, 2, NCOL), nl.uint32)
    mf = _sb((P, 2, NCOL), nl.bfloat16)
    wb = _sb((P, NCOL, D), nl.uint8)
    sb_ = _sb((P, NCOL, SD), nl.uint8)
    V = _sb((P, 2, NCOL, RW), nl.bfloat16)
    for t in range(NT):
        if t % 2 != 0:  # program 0: even tiles, program 1: odd tiles (both trace the same instruction count)
            continue
        r0 = (t + prg) * P
        # 1. hash (engram_kernel.hash_columns)
        nisa.dma_copy(dst=w, src=win.ap(pattern=[[NS, P], [1, NS]], offset=r0 * NS), **_DMA)
        nisa.tensor_copy(dst=wu, src=w)
        for l in range(2):
            for s in range(NS):
                nisa.dma_copy(dst=g8[s], src=limbs[l].ap(pattern=[[NS * NLIMB, P], [1, NS * NLIMB]], offset=0,
                                                          vector_offset=wu[0:P, s:s + 1], indirect_dim=0))
                nisa.tensor_copy(dst=G[s], src=g8[s][0:P, s * NLIMB:(s + 1) * NLIMB])
            xi = G[0]
            for i in range(1, NS):
                _tt(xn[i - 1], xi, G[i], nl.bitwise_xor)
                xi = xn[i - 1]
                for h in range(8):
                    nisa.tensor_copy(dst=XB[0:P, l, (i - 1) * 8 + h, 0:NLIMB], src=xi)
        _tt(T, XB, C, nl.multiply)  # < 2^7 * 2^24
        Tm = _modp(T, PB, IB, mb4)  # < 2^24
        _tt(S, Tm[0:P, 0:2, 0:NCOL, 0], Tm[0:P, 0:2, 0:NCOL, 1], nl.add)
        for k in range(2, NLIMB):
            _tt(S, S, Tm[0:P, 0:2, 0:NCOL, k], nl.add)  # < 9 * 2^24
        Sm = _modp(S, Pk, Ik, mb3)
        _tt(ids, Sm, Ok, nl.add)
        # 2. shard-local rows (engram_kernel.gather_masked)
        _tt(loc, ids, fi, nl.subtract)
        _tt(ge, loc, zero, nl.greater_equal)
        _tt(lt, loc, he, nl.less)
        _tt(inr, ge, lt, nl.multiply)
        _tt(loc, loc, inr, nl.multiply)  # out of shard -> row 0 (masked below)
        nisa.tensor_copy(dst=lu, src=loc)
        nisa.tensor_copy(dst=mf, src=inr)
        # 3. gather + mask -> [P, 2, 24, 264] bf16 small integers
        for l, (wt, st) in enumerate(tables):
            for c in range(NCOL):
                nisa.dma_copy(dst=wb[0:P, c, 0:D], src=wt.ap(pattern=[[D, P], [1, D]], offset=0,
                                                             vector_offset=lu[0:P, l, c:c + 1], indirect_dim=0))
                nisa.dma_copy(dst=sb_[0:P, c, 0:SD], src=st.ap(pattern=[[SD, P], [1, SD]], offset=0,
                                                               vector_offset=lu[0:P, l, c:c + 1], indirect_dim=0))
            nisa.tensor_tensor(dst=V[0:P, l, 0:NCOL, 0:D], data1=wb,
                               data2=mf[0:P, l, 0:NCOL].reshape((P, NCOL, 1)).broadcast(2, D), op=nl.multiply)
            nisa.tensor_tensor(dst=V[0:P, l, 0:NCOL, D:RW], data1=sb_,
                               data2=mf[0:P, l, 0:NCOL].reshape((P, NCOL, 1)).broadcast(2, SD), op=nl.multiply)
        nisa.dma_copy(dst=out.ap(pattern=[[F, P], [1, F]], offset=r0 * F), src=V.reshape((P, F)), **_DMA)
    nisa.core_barrier(out, (0, 1))
    return out


@nki.jit
def engram_decode_kernel(b):
    """b [N, 264] bf16 (e4m3fn bytes, then e8m0 scales, as small integers) -> [N, 256] bf16 values
    (engram_kernel.decode_rows on 128-row tiles; program p: tiles p, p + 2, ...)."""
    N = b.shape[0]
    NT = N // P
    assert N % (2 * P) == 0
    sync_inputs(b)
    out = nl.ndarray((N, D), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="eg_dec_out")
    nisa.core_barrier(out, (0, 1))
    prg = nl.program_id(0)
    bt = _sb((P, RW), nl.bfloat16)
    bi = _sb((P, RW), nl.int32)
    x = _sb((P, D), nl.int32)
    mb = _sb((P, D), nl.int32)
    sub = _sb((P, D))
    v = _sb((P, D))
    sg = _sb((P, D))
    sf = _sb((P, D))
    sb2 = _sb((P, SD), nl.int32)
    o = _sb((P, D), nl.bfloat16)
    for t in range(NT):
        if t % 2 != 0:
            continue
        r0 = (t + prg) * P
        nisa.dma_copy(dst=bt, src=b.ap(pattern=[[RW, P], [1, RW]], offset=r0 * RW), **_DMA)
        nisa.tensor_copy(dst=bi, src=bt)
        nisa.tensor_scalar(dst=x, data=bi[0:P, 0:D], op0=nl.bitwise_and, operand0=127)
        # magnitude bits (x << 20) + (120 << 23) = 2^20 (x + 960): exact in any arithmetic
        nisa.tensor_scalar(dst=mb, data=x, op0=nl.add, operand0=960, op1=nl.multiply, operand1=1 << 20)
        mag = mb.view(nl.float32)
        # exponent 0: mag = 2^-7 (1 + m / 8), the subnormal m 2^-9 = 2 mag - 2^-6
        nisa.tensor_scalar(dst=sub, data=x, op0=nl.less, operand0=8)
        nisa.tensor_tensor(dst=v, data1=sub, data2=mag, op=nl.multiply)
        nisa.tensor_tensor(dst=v, data1=v, data2=mag, op=nl.add)
        nisa.scalar_tensor_tensor(dst=v, data=sub, op0=nl.multiply, operand0=-(2.0 ** -6), op1=nl.add, operand1=v)
        nisa.tensor_scalar(dst=sg, data=bi[0:P, 0:D], op0=nl.greater_equal, operand0=128)
        nisa.tensor_scalar(dst=sf, data=sg, op0=nl.multiply, operand0=-2.0, op1=nl.add, operand1=1.0)
        nisa.tensor_tensor(dst=v, data1=v, data2=sf, op=nl.multiply)
        nisa.tensor_scalar(dst=sb2, data=bi[0:P, D:RW], op0=nl.multiply, operand0=1 << 23)  # 2^(s - 127) bits
        scl = sb2.view(nl.float32)
        nisa.tensor_tensor(dst=o.reshape((P, SD, 32)), data1=v.reshape((P, SD, 32)),
                           data2=scl.reshape((P, SD, 1)).broadcast(2, 32), op=nl.multiply)
        nisa.dma_copy(dst=out.ap(pattern=[[D, P], [1, D]], offset=r0 * D), src=o, **_DMA)
    nisa.core_barrier(out, (0, 1))
    return out

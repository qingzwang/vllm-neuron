# SPDX-License-Identifier: Apache-2.0
"""mHC of a sublayer on the prefill row layout (rows on partitions), NKI, LNC2 (program p: rows [p R/2, (p+1) R/2)).

hc_front_kernel (ops.hc_mixes + ops.hc_pre + ops.rmsnorm of one sublayer, the reference's math in fp32):
    flat = h.flatten(1) (fp32) [R, 4 D];  m = (flat @ fn) * rsqrt(mean(flat^2) + eps)      fn [4 D, 24] fp32
    pre_next = sigmoid(m[:4] s0 + b[:4]) + hc_eps ; post = 2 sigmoid(m[4:8] s1 + b[4:8])
    comb = softmax_k(m[8:] s2 + b[8:]) + hc_eps ; comb /= colsum + hc_eps ; 19 x (rowsum, colsum)   [R, 4 (i), 4 (j)]
    x = bf16(rmsnorm(bf16(sum_s pre_prev_s h_s)) * w)
  -> x [R, D] bf16, mix [R, 24] fp32 (pre_next | post | comb row-major).
  flat @ fn runs on the PE: bf16 transposes of the h tile (exact), fp32 matmuls accumulated in PSUM.
hc_post_kernel (ops.hc_post): new_j = bf16(post_j y + sum_i comb[i, j] h_i) -> [R, 4, D] bf16.
"""
import nki
import nki.isa as nisa
import nki.language as nl

from deepseek_v41_neuron.pf.kernels.lnc import sync_inputs

F32, BF16 = nl.float32, nl.bfloat16
_P = 128
HC = 4
NMIX = (2 + HC) * HC


def _sb(shape, dtype=F32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _entry_sync(*outs):
    """Both programs reach the kernel before either writes an output: LNC2 runs
    the two halves of the preceding XLA op on the two cores, and a buffer XLA reuses for this kernel's output may
    still be read by the other core."""
    for o in outs:
        nisa.core_barrier(o, (0, 1))


def _row_tiles(R):
    half = R // 2
    pid = nl.program_id(0)
    base = pid * half
    return [(base + r0, min(_P, half - r0)) for r0 in range(0, half, _P)]


def _spread(nr, D):
    """Partitions a row: its D elements over sp pieces of D / sp (row r, piece p on partition r sp + p), so that few
    rows still fill the tile and an elementwise op is D / sp deep."""
    sp = 1
    while nr * sp * 2 <= _P and D % (sp * 2 * _P) == 0:
        sp *= 2
    return sp


def _spread_dma(hbm, sb, nr, sp, row, piece, free, offset, load, name):
    """DMA between hbm and the spread tile sb [nr sp, *free]: HBM element strides ``row`` a row, ``piece`` a piece and
    ``free`` along the free dimensions."""
    dims = list(sb.shape[1:])
    size = 1
    for d in dims:
        size *= d
    steps = [size // dims[0]] if len(dims) > 1 else []
    hp, sp_ = [[f, d] for f, d in zip(free, dims)], [[f, d] for f, d in zip(steps + [1], dims)]
    if sp == 1:
        a, b = hbm.ap(pattern=[[row, nr]] + hp, offset=offset), sb
    else:
        a = hbm.ap(pattern=[[row, nr], [piece, sp]] + hp, offset=offset)
        b = sb.ap(pattern=[[sp * size, nr], [size, sp]] + sp_, partition_axes=[0, 1])
    nisa.dma_copy(dst=b if load else a, src=a if load else b, dge_mode=nisa.dge_mode.hwdge, name=name)


class _Rows:
    """Row sums over the pieces of a spread tile, and per-row values back on every piece (matmuls with 0 / 1)."""

    def __init__(self, nr, sp):
        self.nr, self.sp, self.np = nr, sp, nr * sp
        if sp == 1:
            return
        sh = sp.bit_length() - 1
        lane = _sb((self.np, 1), nl.int32)
        nisa.iota(dst=lane, pattern=[[1, 1]], offset=0, channel_multiplier=1)
        nisa.tensor_scalar(dst=lane, data=lane, op0=nl.right_shift, operand0=sh)
        lf = _sb((self.np, 1))
        nisa.tensor_copy(dst=lf, src=lane)
        self.gather = _sb((self.np, nr))  # [piece, row]: 1 where the piece is the row's
        nisa.iota(dst=self.gather, pattern=[[1, nr]], offset=0, channel_multiplier=0)
        nisa.tensor_scalar(dst=self.gather, data=self.gather, op0=nl.equal, operand0=lf)
        ci = _sb((nr, self.np), nl.int32)
        nisa.iota(dst=ci, pattern=[[1, self.np]], offset=0, channel_multiplier=0)
        nisa.tensor_scalar(dst=ci, data=ci, op0=nl.right_shift, operand0=sh)
        rf = _sb((nr, 1))
        nisa.iota(dst=rf, pattern=[[1, 1]], offset=0, channel_multiplier=1)
        self.scatter = _sb((nr, self.np))
        nisa.tensor_copy(dst=self.scatter, src=ci)
        nisa.tensor_scalar(dst=self.scatter, data=self.scatter, op0=nl.equal, operand0=rf)

    def total(self, part):
        """[np, 1] -> [nr, 1]: the sum over each row's pieces."""
        if self.sp == 1:
            return part
        ps = nl.ndarray((self.nr, 1), dtype=F32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps, stationary=self.gather, moving=part)
        out = _sb((self.nr, 1))
        nisa.tensor_copy(dst=out, src=ps)
        return out

    def every(self, v):
        """[nr, 1] -> [np, 1]: each row's value on all of its pieces."""
        if self.sp == 1:
            return v
        ps = nl.ndarray((self.np, 1), dtype=F32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps, stationary=self.scatter, moving=v)
        out = _sb((self.np, 1))
        nisa.tensor_copy(dst=out, src=ps)
        return out


@nki.jit
def hc_front_kernel(h, pre_prev, fn, scale, base, normw, eps: float, hc_eps: float, iters: int):
    """h [R, 4 D] bf16 (flat streams), pre_prev [R, 4] fp32, fn [4 D, 24] fp32, scale [1, 3] fp32, base [1, 24] fp32, normw [1, D]
    fp32 -> x [R, D] bf16, mix [R, 24] fp32."""
    R, W = h.shape
    D = normw.shape[1]
    n = W // D
    NC = W // _P
    assert R % 2 == 0 and W % _P == 0
    sync_inputs(h, pre_prev)
    x_out = nl.ndarray((R, D), dtype=BF16, buffer=nl.shared_hbm, name="hc_x_out")
    mix_out = nl.ndarray((R, NMIX), dtype=F32, buffer=nl.shared_hbm, name="hc_mix_out")
    _entry_sync(x_out, mix_out)
    # constants: fn as [128, NC, 24] (chunk c: rows c 128 .. c 128 + 127), scale / base / norm broadcast to all rows
    fn_sb = _sb((_P, NC, NMIX))
    nisa.dma_copy(dst=fn_sb, src=fn.ap(pattern=[[NMIX, _P], [_P * NMIX, NC], [1, NMIX]], offset=0), name="hf_fn")
    sc = _sb((_P, 3))
    nisa.dma_copy(dst=sc, src=scale.ap(pattern=[[0, _P], [1, 3]], offset=0), name="hf_sc")
    bs = _sb((_P, NMIX))
    nisa.dma_copy(dst=bs, src=base.ap(pattern=[[0, _P], [1, NMIX]], offset=0), name="hf_bs")
    sums = {}
    for ti, (r0, nr) in enumerate(_row_tiles(R)):
        sp = _spread(nr, D)
        DP, NPT = D // sp, nr * sp
        if nr not in sums:
            nw = _sb((NPT, DP))
            _spread_dma(normw, nw, nr, sp, 0, DP, [1], 0, True, f"hf_nw{ti}")
            sums[nr] = (_Rows(nr, sp), nw)
        rows, nw = sums[nr]
        hs = _sb((NPT, n, DP), BF16)
        _spread_dma(h, hs, nr, sp, W, DP, [D, 1], r0 * W, True, f"hf_hs{ti}")
        pp = _sb((NPT, n))
        _spread_dma(pre_prev, pp, nr, sp, n, 0, [1], r0 * n, True, f"hf_pp{ti}")
        # ---- m = flat @ fn (PE, fp32): 128 columns of every piece in one transpose
        mps = nl.ndarray((_P, NMIX), dtype=F32, buffer=nl.psum)
        for s in range(n):
            for x in range(DP // _P):
                tp = nl.ndarray((_P, NPT), dtype=BF16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp, data=hs[0:NPT, s, x * _P:(x + 1) * _P])
                hT = _sb((_P, NPT))
                nisa.tensor_copy(dst=hT, src=tp)
                for p in range(sp):
                    c = (s * D + p * DP) // _P + x
                    nisa.nc_matmul(dst=mps[0:nr, 0:NMIX], stationary=hT[0:_P, p:NPT:sp], moving=fn_sb[0:_P, c, 0:NMIX])
        m = _sb((_P, NMIX))
        nisa.tensor_copy(dst=m[0:nr], src=mps[0:nr])
        # ---- rsqrt(mean(flat^2) + eps), in D-wide pieces
        part = _sb((NPT, n))
        for s in range(n):
            nisa.activation(dst=_sb((NPT, DP)), op=nl.square, data=hs[0:NPT, s, 0:DP], reduce_op=nl.add,
                            reduce_res=part[0:NPT, s:s + 1])
        psum_ = _sb((NPT, 1))
        nisa.tensor_reduce(dst=psum_, op=nl.add, data=part, axis=1, keepdims=True)
        rs = rows.total(psum_)
        nisa.tensor_scalar(dst=rs[0:nr], data=rs[0:nr], op0=nl.multiply, operand0=1.0 / W, op1=nl.add, operand1=eps)
        nisa.activation(dst=rs[0:nr], op=nl.rsqrt, data=rs[0:nr])
        nisa.tensor_scalar(dst=m[0:nr], data=m[0:nr], op0=nl.multiply, operand0=rs[0:nr])
        # ---- affine, pre / post / comb
        g = _sb((_P, NMIX))
        for k, (a, b) in enumerate(((0, HC), (HC, 2 * HC), (2 * HC, NMIX))):
            nisa.tensor_scalar(dst=g[0:nr, a:b], data=m[0:nr, a:b], op0=nl.multiply, operand0=sc[0:nr, k:k + 1])
        nisa.tensor_tensor(dst=g[0:nr], data1=g[0:nr], data2=bs[0:nr], op=nl.add)
        mix = _sb((_P, NMIX))
        nisa.activation(dst=mix[0:nr, 0:HC], op=nl.sigmoid, data=g[0:nr, 0:HC])
        nisa.tensor_scalar(dst=mix[0:nr, 0:HC], data=mix[0:nr, 0:HC], op0=nl.add, operand0=hc_eps)
        nisa.activation(dst=mix[0:nr, HC:2 * HC], op=nl.sigmoid, data=g[0:nr, HC:2 * HC])
        nisa.tensor_scalar(dst=mix[0:nr, HC:2 * HC], data=mix[0:nr, HC:2 * HC], op0=nl.multiply, operand0=2.0)
        cb = _sb((_P, HC, HC))
        nisa.tensor_copy(dst=cb[0:nr].reshape((nr, HC * HC)), src=g[0:nr, 2 * HC:NMIX])
        mx = _sb((_P, HC, 1))
        nisa.tensor_reduce(dst=mx[0:nr], op=nl.maximum, data=cb[0:nr], axis=2, keepdims=True)
        nisa.tensor_tensor(dst=cb[0:nr], data1=cb[0:nr], data2=mx[0:nr].broadcast(2, HC), op=nl.subtract)
        nisa.activation(dst=cb[0:nr], op=nl.exp, data=cb[0:nr])
        rsum = _sb((_P, HC, 1))
        nisa.tensor_reduce(dst=rsum[0:nr], op=nl.add, data=cb[0:nr], axis=2, keepdims=True)
        nisa.reciprocal(dst=rsum[0:nr], data=rsum[0:nr])  # (tensor_tensor divide fails ISA validation)
        nisa.tensor_tensor(dst=cb[0:nr], data1=cb[0:nr], data2=rsum[0:nr].broadcast(2, HC), op=nl.multiply)
        nisa.tensor_scalar(dst=cb[0:nr], data=cb[0:nr], op0=nl.add, operand0=hc_eps)
        csum = _sb((_P, 1, HC))

        def _colnorm():
            nisa.tensor_tensor(dst=csum[0:nr, 0, 0:HC], data1=cb[0:nr, 0, 0:HC], data2=cb[0:nr, 1, 0:HC], op=nl.add)
            for i in range(2, HC):
                nisa.tensor_tensor(dst=csum[0:nr, 0, 0:HC], data1=csum[0:nr, 0, 0:HC], data2=cb[0:nr, i, 0:HC],
                                   op=nl.add)
            nisa.tensor_scalar(dst=csum[0:nr], data=csum[0:nr], op0=nl.add, operand0=hc_eps)
            nisa.reciprocal(dst=csum[0:nr], data=csum[0:nr])
            nisa.tensor_tensor(dst=cb[0:nr], data1=cb[0:nr], data2=csum[0:nr].broadcast(1, HC), op=nl.multiply)

        def _rownorm():
            nisa.tensor_reduce(dst=rsum[0:nr], op=nl.add, data=cb[0:nr], axis=2, keepdims=True)
            nisa.tensor_scalar(dst=rsum[0:nr], data=rsum[0:nr], op0=nl.add, operand0=hc_eps)
            nisa.reciprocal(dst=rsum[0:nr], data=rsum[0:nr])
            nisa.tensor_tensor(dst=cb[0:nr], data1=cb[0:nr], data2=rsum[0:nr].broadcast(2, HC), op=nl.multiply)

        _colnorm()
        for _ in range(iters - 1):
            _rownorm()
            _colnorm()
        nisa.tensor_copy(dst=mix[0:nr, 2 * HC:NMIX], src=cb[0:nr].reshape((nr, HC * HC)))
        nisa.dma_copy(dst=mix_out.ap(pattern=[[NMIX, nr], [1, NMIX]], offset=r0 * NMIX), src=mix[0:nr],
                      name=f"hf_mix{ti}")
        # ---- x = rmsnorm(bf16(sum_s pre_prev_s h_s)) * w
        acc = _sb((NPT, DP))
        nisa.tensor_scalar(dst=acc, data=hs[0:NPT, 0, 0:DP], op0=nl.multiply, operand0=pp[0:NPT, 0:1])
        for s in range(1, n):
            nisa.scalar_tensor_tensor(dst=acc, data=hs[0:NPT, s, 0:DP], op0=nl.multiply, operand0=pp[0:NPT, s:s + 1],
                                      op1=nl.add, operand1=acc)
        xb = _sb((NPT, DP), BF16)
        nisa.tensor_copy(dst=xb, src=acc)  # hc_pre output (bf16)
        vp = _sb((NPT, 1))
        nisa.activation(dst=_sb((NPT, DP)), op=nl.square, data=xb, reduce_op=nl.add, reduce_res=vp)
        vr = rows.total(vp)
        nisa.tensor_scalar(dst=vr[0:nr], data=vr[0:nr], op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=eps)
        nisa.activation(dst=vr[0:nr], op=nl.rsqrt, data=vr[0:nr])
        xo = _sb((NPT, DP), BF16)
        nisa.scalar_tensor_tensor(dst=xo, data=xb, op0=nl.multiply, operand0=rows.every(vr), op1=nl.multiply,
                                  operand1=nw)
        _spread_dma(x_out, xo, nr, sp, D, DP, [1], r0 * D, False, f"hf_x{ti}")
    nisa.core_barrier(x_out, (0, 1))
    nisa.core_barrier(mix_out, (0, 1))
    return x_out, mix_out


@nki.jit
def hc_post_kernel(y, h, mix):
    """y [R, D] bf16, h [R, 4 D] bf16 (the streams flat: 2D in and out, XLA re-lays out 3D custom-call operands),
    mix [R, 24] fp32 (post at 4:8, comb at 8:24) -> [R, 4 D] bf16.
    Rows spread over the partitions (_spread; full tiles in column halves): fp32 copies of the inputs on ACT, the
    multiply-adds of the output streams on DVE."""
    R, W = h.shape
    D = y.shape[1]
    n = W // D
    sync_inputs(y, h, mix)
    out = nl.ndarray((R, W), dtype=BF16, buffer=nl.shared_hbm, name="hc_out")
    _entry_sync(out)
    for ti, (r0, nr) in enumerate(_row_tiles(R)):
        sp = _spread(nr, D)
        DP, NPT = D // sp, nr * sp
        DC = min(DP, D // 2)
        mx = _sb((NPT, NMIX))
        _spread_dma(mix, mx, nr, sp, NMIX, 0, [1], r0 * NMIX, True, f"hp_m{ti}")
        for c0 in range(0, DP, DC):
            ht = _sb((NPT, n, DC), BF16)
            _spread_dma(h, ht, nr, sp, W, DP, [D, 1], r0 * W + c0, True, f"hp_h{ti}_{c0}")
            yt = _sb((NPT, DC), BF16)
            _spread_dma(y, yt, nr, sp, D, DP, [1], r0 * D + c0, True, f"hp_y{ti}_{c0}")
            hf = _sb((NPT, n, DC))
            for i in range(n):
                nisa.tensor_copy(dst=hf[0:NPT, i, 0:DC], src=ht[0:NPT, i, 0:DC], engine=nisa.scalar_engine)
            yf = _sb((NPT, DC))
            nisa.tensor_copy(dst=yf, src=yt, engine=nisa.scalar_engine)
            ob = _sb((NPT, n, DC), BF16)
            for j in range(n):
                eng = nisa.vector_engine if j % 2 == 0 else nisa.gpsimd_engine
                acc = _sb((NPT, DC))
                nisa.tensor_scalar(dst=acc, data=yf, op0=nl.multiply, operand0=mx[0:NPT, HC + j:HC + j + 1], engine=eng)
                for i in range(n):
                    c = 2 * HC + i * HC + j
                    nisa.scalar_tensor_tensor(dst=acc if i < n - 1 else ob[0:NPT, j, 0:DC], data=hf[0:NPT, i, 0:DC],
                                              op0=nl.multiply, operand0=mx[0:NPT, c:c + 1], op1=nl.add, operand1=acc)
            _spread_dma(out, ob, nr, sp, W, DP, [D, 1], r0 * W + c0, False, f"hp_o{ti}_{c0}")
    nisa.core_barrier(out, (0, 1))
    return out

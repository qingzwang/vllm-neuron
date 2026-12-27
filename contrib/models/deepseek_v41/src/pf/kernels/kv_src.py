# SPDX-License-Identifier: Apache-2.0
"""KV-source layer compressor (ratio 2) + index keys on the CP rows (NKI, LNC2: program p takes the groups
[p G/2, (p+1) G/2) of G = R/2 row pairs), as layer.attn_block's kv-source branch before the world gathers:

    kv = x @ wkv, sc = x @ wgate (fp32 accumulation of bf16)            [R, 512] each   (ops.compress2)
    pooled = sum over the pair (2g, 2g+1) of kv * softmax(sc)            [G, 512]
    lat = rmsnorm(bf16(pooled), cmp_norm)                                [G, 512] bf16
    ik = fp4_fq(rope(rmsnorm(bf16(lat @ idx_wk), idx_knorm)))           [G, 128] bf16
    ck = fp4_e4m3_fq(rope(lat), 16)                                      [G, 512] bf16
    carry = cat(kv, sc)                                                  [R, 1024] fp32
Each pair's two rows are loaded into the same partition (even / odd row tiles), so the pair softmax is elementwise.
"""
import nki
import nki.isa as nisa
import nki.language as nl

from deepseek_v41_neuron.pf.kernels.fq import _pow2, fp4_tile, rne
from deepseek_v41_neuron.pf.kernels.linear import _gemm
from deepseek_v41_neuron.pf.kernels.lnc import sync_inputs

F32, BF16 = nl.float32, nl.bfloat16
_P = 128
NC = 512  # compressed width
NI = 128  # index key width
GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _sb(shape, dtype=F32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _rope_tail(t_bf, N, cs, sn, nr):
    """In place on bf16 t_bf [nr, N]: RoPE of the last 64 channels (interleaved pairs), fp32 math, bf16 out."""
    tail = t_bf[0:nr, N - 64:N].reshape((nr, 32, 2))
    a = _sb((_P, 32))
    b = _sb((_P, 32))
    nisa.tensor_copy(dst=a[0:nr], src=tail[0:nr, 0:32, 0])
    nisa.tensor_copy(dst=b[0:nr], src=tail[0:nr, 0:32, 1])
    t1 = _sb((_P, 32))
    t2 = _sb((_P, 32))
    ra = _sb((_P, 32))
    nisa.tensor_tensor(dst=t1[0:nr], data1=a[0:nr], data2=cs, op=nl.multiply)
    nisa.tensor_tensor(dst=t2[0:nr], data1=b[0:nr], data2=sn, op=nl.multiply)
    nisa.tensor_tensor(dst=ra[0:nr], data1=t1[0:nr], data2=t2[0:nr], op=nl.subtract)
    nisa.tensor_tensor(dst=t1[0:nr], data1=b[0:nr], data2=cs, op=nl.multiply)
    nisa.tensor_tensor(dst=t2[0:nr], data1=a[0:nr], data2=sn, op=nl.multiply)
    nisa.tensor_tensor(dst=t1[0:nr], data1=t1[0:nr], data2=t2[0:nr], op=nl.add)
    nisa.tensor_copy(dst=tail[0:nr, 0:32, 0], src=ra[0:nr])
    nisa.tensor_copy(dst=tail[0:nr, 0:32, 1], src=t1[0:nr])


def fp4_e4m3_tile(xt, rows, K, block=16):
    """quant.fp4_e4m3_fq of bf16 xt[0:rows, 0:K] -> new bf16 tile: s = e4m3 RNE of amax / 6 (amax >= 6 * 2^-9,
    min normal exponent -6), e2m1 rounding of |x| / s decided by comparing |x| with the grid midpoints times s
    (ties to the even grid point), sign of x, y = q s (exact in bf16)."""
    nb = K // block
    xf = _sb((rows, nb, block))
    nisa.tensor_copy(dst=xf.reshape((rows, K)), src=xt[0:rows, 0:K])
    a = _sb((rows, nb, block))
    nisa.activation(dst=a, op=nl.abs, data=xf)
    amax = _sb((rows, nb, 1))
    nisa.tensor_reduce(dst=amax, op=nl.maximum, data=a, axis=2, keepdims=True)
    nisa.tensor_scalar(dst=amax, data=amax, op0=nl.maximum, operand0=6.0 * 2.0 ** -9)
    # s = _rne_grid(amax * (1/6), 3, -6) = round((v / 2^e) * 8) * 2^e / 8 with 2^e = pow2(max(v, 2^-6))
    v = _sb((rows, nb, 1))
    nisa.tensor_scalar(dst=v, data=amax, op0=nl.multiply, operand0=1.0 / 6.0)
    vc = _sb((rows, nb, 1))
    nisa.tensor_scalar(dst=vc, data=v, op0=nl.maximum, operand0=2.0 ** -6)
    q2 = _sb((rows, nb, 1))
    _pow2(q2, vc)
    iq = _sb((rows, nb, 1))
    nisa.reciprocal(dst=iq, data=q2)  # exact: a power of two
    s = _sb((rows, nb, 1))
    nisa.tensor_tensor(dst=s, data1=v, data2=iq, op=nl.multiply)
    nisa.tensor_scalar(dst=s, data=s, op0=nl.multiply, operand0=8.0)
    rne(s, s)
    nisa.tensor_tensor(dst=s, data1=s, data2=q2, op=nl.multiply)
    nisa.tensor_scalar(dst=s, data=s, op0=nl.multiply, operand0=0.125)
    # q = sum_k (grid[k+1] - grid[k]) * [a > m_k or (a == m_k and k + 1 even)], m_k = (grid[k] + grid[k+1]) / 2 s
    q = _sb((rows, nb, block))
    nisa.memset(dst=q, value=0.0)
    m = _sb((rows, nb, 1))
    up = _sb((rows, nb, block))
    eq = _sb((rows, nb, block))
    for k in range(7):
        nisa.tensor_scalar(dst=m, data=s, op0=nl.multiply, operand0=(GRID[k] + GRID[k + 1]) * 0.5)
        mb = m.broadcast(2, block)
        nisa.tensor_tensor(dst=up, data1=a, data2=mb, op=nl.greater)
        if (k + 1) % 2 == 0:
            nisa.tensor_tensor(dst=eq, data1=a, data2=mb, op=nl.equal)
            nisa.tensor_tensor(dst=up, data1=up, data2=eq, op=nl.add)
        nisa.scalar_tensor_tensor(dst=q, data=up, op0=nl.multiply, operand0=GRID[k + 1] - GRID[k], op1=nl.add,
                                  operand1=q)
    # sign: q * (1 - 2 [x < 0])
    sg = _sb((rows, nb, block))
    nisa.tensor_scalar(dst=sg, data=xf, op0=nl.less, operand0=0.0, op1=nl.multiply, operand1=-2.0)
    nisa.tensor_scalar(dst=sg, data=sg, op0=nl.add, operand0=1.0)
    nisa.tensor_tensor(dst=q, data1=q, data2=sg, op=nl.multiply)
    y = _sb((rows, K), BF16)
    nisa.tensor_tensor(dst=y.reshape((rows, nb, block)), data1=q, data2=s.broadcast(2, block), op=nl.multiply)
    return y


def _rmsnorm_rows(t_bf, w_sb, nr, N, eps):
    """In place on bf16 t_bf [nr, N]: bf16(w * (t * rsqrt(mean(t^2) + eps))) in fp32."""
    tf = _sb((_P, N))
    nisa.tensor_copy(dst=tf[0:nr], src=t_bf[0:nr])
    sq = _sb((_P, N))
    nisa.tensor_tensor(dst=sq[0:nr], data1=tf[0:nr], data2=tf[0:nr], op=nl.multiply)
    v = _sb((_P, 1))
    nisa.tensor_reduce(dst=v[0:nr], op=nl.add, data=sq[0:nr], axis=1, keepdims=True)
    nisa.tensor_scalar(dst=v[0:nr], data=v[0:nr], op0=nl.multiply, operand0=1.0 / N, op1=nl.add, operand1=eps)
    nisa.activation(dst=v[0:nr], op=nl.rsqrt, data=v[0:nr])
    nisa.tensor_scalar(dst=tf[0:nr], data=tf[0:nr], op0=nl.multiply, operand0=v[0:nr])
    nisa.tensor_tensor(dst=tf[0:nr], data1=tf[0:nr], data2=w_sb[0:nr], op=nl.multiply)
    nisa.tensor_copy(dst=t_bf[0:nr], src=tf[0:nr])


@nki.jit
def kv_src_kernel(x, wkv, wgate, cmp_norm, idx_wk, idx_knorm, cos, sin, eps: float):
    """x [R, K] bf16 (R % 4 == 0), wkv / wgate [K, 512] bf16, cmp_norm [1, 512] fp32, idx_wk [512, 128] bf16,
    idx_knorm [1, 128] fp32, cos / sin [R/2, 32] fp32 (the groups' positions)
    -> ck [R/2, 512] bf16, ik [R/2, 128] bf16, carry [R, 1024] fp32."""
    R, K = x.shape
    G = R // 2
    assert R % 4 == 0 and K % _P == 0 and wkv.shape[1] == NC and idx_wk.shape[1] == NI
    KT = K // _P
    sync_inputs(x, cos, sin)
    ck_out = nl.ndarray((G, NC), dtype=BF16, buffer=nl.shared_hbm, name="kv_src_ck_out")
    ik_out = nl.ndarray((G, NI), dtype=BF16, buffer=nl.shared_hbm, name="kv_src_ik_out")
    carry = nl.ndarray((R, 2 * NC), dtype=F32, buffer=nl.shared_hbm, name="kv_src_carry")
    half = G // 2
    pid = nl.program_id(0)
    gtiles = [(pid * half + g, min(_P, half - g)) for g in range(0, half, _P)]
    T = len(gtiles)
    # x^T of the even (virtual tiles 0..T-1) and odd (T..2T-1) rows of every group tile
    xT = _sb((_P, 2 * T, KT, _P), BF16)
    for par in range(2):
        for ti, (g0, ng) in enumerate(gtiles):
            xt = _sb((_P, K), BF16)
            nisa.dma_copy(dst=xt[0:ng], src=x.ap(pattern=[[2 * K, ng], [1, K]], offset=(2 * g0 + par) * K),
                          name=f"ks_x{par}_{ti}")
            for kc in range(KT):
                tp = nl.ndarray((_P, _P), dtype=BF16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp[0:_P, 0:ng], data=xt[0:ng, kc * _P:(kc + 1) * _P])
                nisa.tensor_copy(dst=xT[0:_P, par * T + ti, kc, 0:ng], src=tp[0:_P, 0:ng])
    vt = [gt for gt in gtiles] + [gt for gt in gtiles]  # (g0, ng) of each virtual tile
    kvs = _sb((_P, 2 * T, NC))
    scs = _sb((_P, 2 * T, NC))

    def sink_to(buf, col):
        def sink(vi, g0, ng, n0, nw, ps):
            nisa.tensor_copy(dst=buf[0:ng, vi, 0:NC], src=ps[0:ng, 0:NC])
            par = vi // T
            nisa.dma_copy(dst=carry.ap(pattern=[[4 * NC, ng], [1, NC]], offset=(2 * g0 + par) * 2 * NC + col),
                          src=buf[0:ng, vi, 0:NC], name=f"ks_c{col}_{vi}")
        return sink

    _gemm(xT, wkv, vt, K, NC, sink_to(kvs, 0), "ks_kv")
    _gemm(xT, wgate, vt, K, NC, sink_to(scs, NC), "ks_sc")
    cw = _sb((_P, NC))
    nisa.dma_copy(dst=cw, src=cmp_norm.ap(pattern=[[0, _P], [1, NC]], offset=0), name="ks_cw")
    kw = _sb((_P, NI))
    nisa.dma_copy(dst=kw, src=idx_knorm.ap(pattern=[[0, _P], [1, NI]], offset=0), name="ks_kw")
    wk = _sb((_P, NC // _P, NI), BF16)
    nisa.dma_copy(dst=wk, src=idx_wk.ap(pattern=[[NI, _P], [_P * NI, NC // _P], [1, NI]], offset=0), name="ks_wk")
    for ti, (g0, ng) in enumerate(gtiles):
        e, o = ti, T + ti
        # pair softmax: w_e = exp(s_e - m) / (exp(s_e - m) + exp(s_o - m)), m = max(s_e, s_o)
        mx = _sb((_P, NC))
        nisa.tensor_tensor(dst=mx[0:ng], data1=scs[0:ng, e], data2=scs[0:ng, o], op=nl.maximum)
        ee = _sb((_P, NC))
        eo = _sb((_P, NC))
        nisa.tensor_tensor(dst=ee[0:ng], data1=scs[0:ng, e], data2=mx[0:ng], op=nl.subtract)
        nisa.activation(dst=ee[0:ng], op=nl.exp, data=ee[0:ng])
        nisa.tensor_tensor(dst=eo[0:ng], data1=scs[0:ng, o], data2=mx[0:ng], op=nl.subtract)
        nisa.activation(dst=eo[0:ng], op=nl.exp, data=eo[0:ng])
        den = _sb((_P, NC))
        nisa.tensor_tensor(dst=den[0:ng], data1=ee[0:ng], data2=eo[0:ng], op=nl.add)
        nisa.reciprocal(dst=den[0:ng], data=den[0:ng])
        nisa.tensor_tensor(dst=ee[0:ng], data1=ee[0:ng], data2=den[0:ng], op=nl.multiply)
        nisa.tensor_tensor(dst=eo[0:ng], data1=eo[0:ng], data2=den[0:ng], op=nl.multiply)
        pe = _sb((_P, NC))
        nisa.tensor_tensor(dst=pe[0:ng], data1=kvs[0:ng, e], data2=ee[0:ng], op=nl.multiply)
        nisa.tensor_tensor(dst=eo[0:ng], data1=kvs[0:ng, o], data2=eo[0:ng], op=nl.multiply)
        nisa.tensor_tensor(dst=pe[0:ng], data1=pe[0:ng], data2=eo[0:ng], op=nl.add)
        lat = _sb((_P, NC), BF16)
        nisa.tensor_copy(dst=lat[0:ng], src=pe[0:ng])  # rb(pooled)
        _rmsnorm_rows(lat, cw, ng, NC, eps)
        cs = _sb((_P, 32))
        sn = _sb((_P, 32))
        nisa.dma_copy(dst=cs[0:ng], src=cos.ap(pattern=[[32, ng], [1, 32]], offset=g0 * 32), name=f"ks_cs{ti}")
        nisa.dma_copy(dst=sn[0:ng], src=sin.ap(pattern=[[32, ng], [1, 32]], offset=g0 * 32), name=f"ks_sn{ti}")
        # index keys: lat^T chunks, GEMM over 512, bf16, rmsnorm, rope, fp4
        latT = _sb((_P, NC // _P, _P), BF16)
        for kc in range(NC // _P):
            tp = nl.ndarray((_P, _P), dtype=BF16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp[0:_P, 0:ng], data=lat[0:ng, kc * _P:(kc + 1) * _P])
            nisa.tensor_copy(dst=latT[0:_P, kc, 0:ng], src=tp[0:_P, 0:ng])
        pk = nl.ndarray((_P, NI), dtype=F32, buffer=nl.psum)
        for kc in range(NC // _P):
            nisa.nc_matmul(dst=pk[0:ng, 0:NI], stationary=latT[0:_P, kc, 0:ng], moving=wk[0:_P, kc, 0:NI])
        ikb = _sb((_P, NI), BF16)
        nisa.tensor_copy(dst=ikb[0:ng], src=pk[0:ng])
        _rmsnorm_rows(ikb, kw, ng, NI, eps)
        _rope_tail(ikb, NI, cs[0:ng], sn[0:ng], ng)
        iy = fp4_tile(ikb, ng, NI)
        nisa.dma_copy(dst=ik_out.ap(pattern=[[NI, ng], [1, NI]], offset=g0 * NI), src=iy[0:ng], name=f"ks_ik{ti}")
        # compressed kv: rope(lat), fp4 with e4m3 block-16 scales
        _rope_tail(lat, NC, cs[0:ng], sn[0:ng], ng)
        cy = fp4_e4m3_tile(lat, ng, NC)
        nisa.dma_copy(dst=ck_out.ap(pattern=[[NC, ng], [1, NC]], offset=g0 * NC), src=cy[0:ng], name=f"ks_ck{ti}")
    nisa.core_barrier(ck_out, (0, 1))
    nisa.core_barrier(ik_out, (0, 1))
    nisa.core_barrier(carry, (0, 1))
    return ck_out, ik_out, carry

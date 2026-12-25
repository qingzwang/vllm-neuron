# SPDX-License-Identifier: Apache-2.0
"""Attention front of a sublayer on the prefill rows (NKI, LNC2: program p takes rows [p R/2, (p+1) R/2)):

    qr = rmsnorm(bf16(act_quant(x) @ wq_a), q_norm)                       [R, 1280] bf16
    kv = act_quant(rope(rmsnorm(bf16(act_quant(x) @ wkv), kv_norm)))      [R, 512] bf16
(ops.linear_q / rmsnorm / rope / act_quant_fq of layer.attn_block; x = the hc_front output). The GEMM contracts
over 5120 on the PE (40 transposes of the quantized x tile; weight chunks of 128 rows streamed, 4 PSUM banks).
"""
import nki
import nki.isa as nisa
import nki.language as nl

from deepseek_v41_neuron.pf.kernels.lnc import sync_inputs

from deepseek_v41_neuron.pf.kernels.actq import _quant_tile
from deepseek_v41_neuron.pf.kernels.hc import _entry_sync
from deepseek_v41_neuron.pf.kernels.sparse_attn import _rope_rows

F32, BF16 = nl.float32, nl.bfloat16
_P = 128
NW = 512  # PSUM bank width (fp32)


def _sb(shape, dtype=F32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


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
def attn_front_fp8_kernel(x, wq_q, wq_s, wk_q, wk_s, q_norm, kv_norm, cos, sin, eps: float):
    """Norm, the query's low-rank projection and the window KV of a chunk, on FP8 weights: wq_q [K, NQ] /
    wk_q [K, NK] uint8 codes (row-major, as the bf16 weights), wq_s [1, NQ] / wk_s [1, NK] fp32 power-of-two column
    scales. The PE runs fp8 moving x bf16 stationary; the fp32 accumulation times the column scale is exact."""
    R, K = x.shape
    NQ = wq_q.shape[1]
    NK = wk_q.shape[1]
    assert R % 2 == 0 and K % 1024 == 0 and NK == 512
    KT = K // _P
    sync_inputs(x, cos, sin)
    qr_out = nl.ndarray((R, NQ), dtype=BF16, buffer=nl.shared_hbm, name="attn_front_qr_out")
    kv_out = nl.ndarray((R, NK), dtype=BF16, buffer=nl.shared_hbm, name="attn_front_kv_out")
    _entry_sync(qr_out, kv_out)
    qw = _sb((_P, NQ))
    nisa.dma_copy(dst=qw, src=q_norm.ap(pattern=[[0, _P], [1, NQ]], offset=0), name="af8_qw")
    kw = _sb((_P, NK))
    nisa.dma_copy(dst=kw, src=kv_norm.ap(pattern=[[0, _P], [1, NK]], offset=0), name="af8_kw")
    qs = _sb((_P, NQ))
    nisa.dma_copy(dst=qs, src=wq_s.ap(pattern=[[0, _P], [1, NQ]], offset=0), name="af8_qs")
    ks = _sb((_P, NK))
    nisa.dma_copy(dst=ks, src=wk_s.ap(pattern=[[0, _P], [1, NK]], offset=0), name="af8_ks")
    chunks = [(0, n0, min(NW, NQ - n0)) for n0 in range(0, NQ, NW)] + [(1, 0, NK)]  # (which, col0, width)
    half = R // 2
    pid = nl.program_id(0)
    for ti, r0l in enumerate(range(0, half, _P)):
        r0 = pid * half + r0l
        nr = min(_P, half - r0l)
        xt = _sb((_P, K), BF16)
        nisa.dma_copy(dst=xt[0:nr], src=x.ap(pattern=[[K, nr], [1, K]], offset=r0 * K), name=f"af8_x{ti}")
        xq = _sb((_P, K), BF16)
        for c0 in range(0, K, 1024):
            piece = _sb((_P, 1024), BF16)
            nisa.tensor_copy(dst=piece[0:nr], src=xt[0:nr, c0:c0 + 1024])
            y = _quant_tile(piece, nr, 1024)
            nisa.tensor_copy(dst=xq[0:nr, c0:c0 + 1024], src=y[0:nr])
        xT = _sb((_P, KT, _P), BF16)
        for kc in range(KT):
            tp = nl.ndarray((_P, _P), dtype=BF16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp[0:_P, 0:nr], data=xq[0:nr, kc * _P:(kc + 1) * _P])
            nisa.tensor_copy(dst=xT[0:_P, kc, 0:nr], src=tp[0:_P, 0:nr])
        ps = [nl.ndarray((_P, NW), dtype=F32, buffer=nl.psum) for _ in chunks]
        for kc in range(KT):
            wq = _sb((_P, NQ), nl.uint8)
            nisa.dma_copy(dst=wq, src=wq_q.ap(pattern=[[NQ, _P], [1, NQ]], offset=kc * _P * NQ), name=f"af8_wq{kc}")
            wk = _sb((_P, NK), nl.uint8)
            nisa.dma_copy(dst=wk, src=wk_q.ap(pattern=[[NK, _P], [1, NK]], offset=kc * _P * NK), name=f"af8_wk{kc}")
            q8, k8 = wq.view(nl.float8_e4m3), wk.view(nl.float8_e4m3)
            for j, (which, n0, nw) in enumerate(chunks):
                src = q8 if which == 0 else k8
                nisa.nc_matmul(dst=ps[j][0:nr, 0:nw], stationary=xT[0:_P, kc, 0:nr], moving=src[0:_P, n0:n0 + nw])
        q_bf = _sb((_P, NQ), BF16)
        kv_bf = _sb((_P, NK), BF16)
        for j, (which, n0, nw) in enumerate(chunks):
            dst = q_bf[0:nr, n0:n0 + nw] if which == 0 else kv_bf[0:nr, 0:NK]
            sc = qs[0:nr, n0:n0 + nw] if which == 0 else ks[0:nr, 0:NK]
            yf = _sb((_P, NW))
            nisa.tensor_tensor(dst=yf[0:nr, 0:nw], data1=ps[j][0:nr, 0:nw], data2=sc, op=nl.multiply)
            nisa.tensor_copy(dst=dst, src=yf[0:nr, 0:nw])  # bf16(fp32 accumulation x scale): exact scale
        _rmsnorm_rows(q_bf, qw, nr, NQ, eps)
        _rmsnorm_rows(kv_bf, kw, nr, NK, eps)
        cs = _sb((_P, 32))
        sn = _sb((_P, 32))
        nisa.dma_copy(dst=cs[0:nr], src=cos.ap(pattern=[[32, nr], [1, 32]], offset=r0 * 32), name=f"af8_c{ti}")
        nisa.dma_copy(dst=sn[0:nr], src=sin.ap(pattern=[[32, nr], [1, 32]], offset=r0 * 32), name=f"af8_s{ti}")
        _rope_rows(kv_bf, cs[0:nr], sn[0:nr], nr, False)
        kq = _quant_tile(kv_bf, nr, NK)
        nisa.dma_copy(dst=qr_out.ap(pattern=[[NQ, nr], [1, NQ]], offset=r0 * NQ), src=q_bf[0:nr], name=f"af8_qo{ti}")
        nisa.dma_copy(dst=kv_out.ap(pattern=[[NK, nr], [1, NK]], offset=r0 * NK), src=kq[0:nr], name=f"af8_ko{ti}")
    nisa.core_barrier(qr_out, (0, 1))
    nisa.core_barrier(kv_out, (0, 1))
    return qr_out, kv_out

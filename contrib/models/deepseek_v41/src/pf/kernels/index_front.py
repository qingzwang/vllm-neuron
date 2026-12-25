# SPDX-License-Identifier: Apache-2.0
"""Indexer front of an index-source layer (NKI, LNC2: program p takes rows [p R/2, (p+1) R/2)), as
layer._index_encoder / _index_tail before the indexer kernel:

    iq = fp4_fq(rope(bf16(act_quant(qr) @ wq_b)))      [R, 32 heads, 128] (RoPE on the last 64 of each head)
    w = bf16(bf16(x @ wproj) * scale)                  [R, 32]
"""
import nki
import nki.isa as nisa
import nki.language as nl

from deepseek_v41_neuron.pf.kernels.fq import fp4_tile
from deepseek_v41_neuron.pf.kernels.linear import _gemm, _load_xT, _sb, _tiles
from deepseek_v41_neuron.pf.kernels.lnc import sync_inputs

BF16 = nl.bfloat16
_P = 128
NH, HD = 32, 128


@nki.jit
def index_front_kernel(qr, x, wq_b, wproj, cos, sin, scale: float):
    """qr [R, 1280] bf16, x [R, 5120] bf16, wq_b [1280, 4096] bf16, wproj [5120, 32] bf16, cos / sin [R, 32] fp32
    -> iq [R, 4096] bf16, w [R, 32] bf16."""
    R, KQ = qr.shape
    K = x.shape[1]
    NQ = wq_b.shape[1]
    assert NQ == NH * HD and R % 2 == 0
    sync_inputs(qr, x, cos, sin)
    iq_out = nl.ndarray((R, NQ), dtype=BF16, buffer=nl.shared_hbm, name="index_front_iq_out")
    w_out = nl.ndarray((R, NH), dtype=BF16, buffer=nl.shared_hbm, name="index_front_w_out")
    tiles = _tiles(R)
    T = len(tiles)
    # iq GEMM into q5 [P, T, heads, 2 halves, 32 pairs, 2]
    qT = _load_xT(qr, tiles, KQ, True, "if_q")
    q5 = _sb((_P, T, NH, 2, 32, 2), BF16)

    def qsink(ti, r0, nr, n0, nw, ps):
        flat = q5[0:_P, ti].reshape((_P, NQ))
        nisa.tensor_copy(dst=flat[0:nr, n0:n0 + nw], src=ps[0:nr, 0:nw])

    _gemm(qT, wq_b, tiles, KQ, NQ, qsink, "if_q")
    # w = bf16(bf16(x @ wproj) * scale)
    xT = _load_xT(x, tiles, K, False, "if_x")

    def wsink(ti, r0, nr, n0, nw, ps):
        wb = _sb((_P, NH), BF16)
        nisa.tensor_copy(dst=wb[0:nr], src=ps[0:nr, 0:NH])
        wf = _sb((_P, NH))
        nisa.tensor_copy(dst=wf[0:nr], src=wb[0:nr])
        nisa.tensor_scalar(dst=wf[0:nr], data=wf[0:nr], op0=nl.multiply, operand0=scale)
        nisa.tensor_copy(dst=wb[0:nr], src=wf[0:nr])
        nisa.dma_copy(dst=w_out.ap(pattern=[[NH, nr], [1, NH]], offset=r0 * NH), src=wb[0:nr], name=f"if_w{ti}")

    _gemm(xT, wproj, tiles, K, NH, wsink, "if_x")
    for ti, (r0, nr) in enumerate(tiles):
        # RoPE of the last 64 channels of every head: pairs (a, b) -> (a c - b s, a s + b c), fp32 math, bf16 out
        cs = _sb((_P, 1, 32))
        sn = _sb((_P, 1, 32))
        nisa.dma_copy(dst=cs[0:nr].reshape((nr, 32)), src=cos.ap(pattern=[[32, nr], [1, 32]], offset=r0 * 32),
                      name=f"if_c{ti}")
        nisa.dma_copy(dst=sn[0:nr].reshape((nr, 32)), src=sin.ap(pattern=[[32, nr], [1, 32]], offset=r0 * 32),
                      name=f"if_s{ti}")
        a = _sb((_P, NH, 32))
        b = _sb((_P, NH, 32))
        nisa.tensor_copy(dst=a[0:nr], src=q5[0:nr, ti, 0:NH, 1, 0:32, 0])
        nisa.tensor_copy(dst=b[0:nr], src=q5[0:nr, ti, 0:NH, 1, 0:32, 1])
        cb, sb_ = cs[0:nr].broadcast(1, NH), sn[0:nr].broadcast(1, NH)
        t1 = _sb((_P, NH, 32))
        t2 = _sb((_P, NH, 32))
        ra = _sb((_P, NH, 32))
        nisa.tensor_tensor(dst=t1[0:nr], data1=a[0:nr], data2=cb, op=nl.multiply)
        nisa.tensor_tensor(dst=t2[0:nr], data1=b[0:nr], data2=sb_, op=nl.multiply)
        nisa.tensor_tensor(dst=ra[0:nr], data1=t1[0:nr], data2=t2[0:nr], op=nl.subtract)
        nisa.tensor_tensor(dst=t1[0:nr], data1=a[0:nr], data2=sb_, op=nl.multiply)
        nisa.tensor_tensor(dst=t2[0:nr], data1=b[0:nr], data2=cb, op=nl.multiply)
        nisa.tensor_tensor(dst=t1[0:nr], data1=t1[0:nr], data2=t2[0:nr], op=nl.add)
        nisa.tensor_copy(dst=q5[0:nr, ti, 0:NH, 1, 0:32, 0], src=ra[0:nr])
        nisa.tensor_copy(dst=q5[0:nr, ti, 0:NH, 1, 0:32, 1], src=t1[0:nr])
        flat = q5[0:_P, ti].reshape((_P, NQ))
        for c0 in range(0, NQ, 1024):
            piece = _sb((_P, 1024), BF16)
            nisa.tensor_copy(dst=piece[0:nr], src=flat[0:nr, c0:c0 + 1024])
            y = fp4_tile(piece, nr, 1024)
            nisa.dma_copy(dst=iq_out.ap(pattern=[[NQ, nr], [1, 1024]], offset=r0 * NQ + c0), src=y[0:nr],
                          name=f"if_o{ti}_{c0}")
    nisa.core_barrier(iq_out, (0, 1))
    nisa.core_barrier(w_out, (0, 1))
    return iq_out, w_out

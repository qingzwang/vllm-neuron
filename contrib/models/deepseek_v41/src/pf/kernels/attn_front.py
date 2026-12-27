# SPDX-License-Identifier: Apache-2.0
"""Attention front of a sublayer on the prefill rows (NKI, LNC2), on FP8 weights:

    qr = rmsnorm(bf16(act_quant(x) @ wq_a), q_norm)                       [R, 1280] bf16
    kv = act_quant(rope(rmsnorm(bf16(act_quant(x) @ wkv), kv_norm)))      [R, 512] bf16

x: the hc_front output. A program takes all rows and half of both outputs' columns, so it reads half of the weights; the
programs add their halves of the norms' sums of squares."""
import nki
import nki.isa as nisa
import nki.language as nl

from deepseek_v41_neuron.pf.kernels.actq import _quant_tile, spread_quantized
from deepseek_v41_neuron.pf.kernels.hc import _spread_dma
from deepseek_v41_neuron.pf.kernels.linear import STATIC, all_tiles, column_scales, column_tile, gemm8_rows, store_columns, transpose_tile
from deepseek_v41_neuron.pf.kernels.lnc import sync_inputs
from deepseek_v41_neuron.pf.kernels.sparse_attn import _rope_rows

F32, BF16 = nl.float32, nl.bfloat16
_P = 128


def _sb(shape, dtype=F32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _rmsnorm_halves(halves, weights, nr, eps):
    """In place on this program's halves of rows, bf16 [nr, N / 2] each: bf16(w * (t * rsqrt(mean(t^2) + eps))) in fp32."""
    me = nl.program_id(0)
    wide, sums, total = [], _sb((nr, len(halves))), _sb((nr, len(halves)))
    for i, half in enumerate(halves):
        N = half.shape[1]
        t, square, part = _sb((nr, N)), _sb((nr, N)), _sb((nr, 1))
        nisa.tensor_copy(dst=t, src=half[0:nr])
        nisa.tensor_tensor(dst=square, data1=t, data2=t, op=nl.multiply)
        nisa.tensor_reduce(dst=part, op=nl.add, data=square, axis=1, keepdims=True)
        nisa.tensor_copy(dst=sums[0:nr, i:i + 1], src=part)
        wide.append(t)
    nisa.sendrecv(src=sums, dst=total, send_to_rank=1 - me, recv_from_rank=1 - me)
    nisa.tensor_tensor(dst=total, data1=total, data2=sums, op=nl.add)
    for i, (half, t, w) in enumerate(zip(halves, wide, weights)):
        v = _sb((nr, 1))
        nisa.tensor_scalar(dst=v, data=total[0:nr, i:i + 1], op0=nl.multiply, operand0=1.0 / (2 * half.shape[1]), op1=nl.add,
                           operand1=eps)
        nisa.activation(dst=v, op=nl.rsqrt, data=v)
        nisa.tensor_scalar(dst=t, data=t, op0=nl.multiply, operand0=v)
        nisa.tensor_tensor(dst=t, data1=t, data2=w[0:nr], op=nl.multiply)
        nisa.tensor_copy(dst=half[0:nr], src=t)


@nki.jit
def attn_front_fp8_kernel(x, wq_q, wq_s, wk_q, wk_s, q_norm, kv_norm, cos, sin, eps: float):
    """x [R, K] bf16; wq_q [2, 128, K / 128, NQ / 2], wk_q [2, 128, K / 128, NK / 2] uint8 codes, wq_s [2, NQ / 2], wk_s
    [2, NK / 2] fp32 power-of-two column scales; q_norm [1, NQ], kv_norm [1, NK], cos, sin [R, 32] fp32."""
    R, K = x.shape
    Qh, Kh, me = wq_q.shape[3], wk_q.shape[3], nl.program_id(0)
    tiles = all_tiles(R)
    T = len(tiles)
    assert K % 1024 == 0 and T <= 4
    sync_inputs(x, cos, sin)
    qr_out = nl.ndarray((R, 2 * Qh), dtype=BF16, buffer=nl.shared_hbm, name="attn_front_qr_out")
    kv_out = nl.ndarray((R, 2 * Kh), dtype=BF16, buffer=nl.shared_hbm, name="attn_front_kv_out")
    sync_inputs(qr_out, kv_out)
    q_weight, q_scale = column_tile(wq_q, me, 0, Qh, "af8_wq"), column_scales(wq_s, me, 0, Qh, "af8_qs")
    k_weight, k_scale = column_tile(wk_q, me, 0, Kh, "af8_wk"), column_scales(wk_s, me, 0, Kh, "af8_ks")
    norms = [column_scales(q_norm.reshape((2, Qh)), me, 0, Qh, "af8_qw"), column_scales(kv_norm.reshape((2, Kh)), me, 0, Kh, "af8_kw")]
    # each program quantizes half of the rows, for both
    quantized = nl.ndarray((R, K), dtype=BF16, buffer=nl.shared_hbm, name="attn_front_quantized")
    y, half, sp = spread_quantized(x)
    _spread_dma(quantized, y, half, sp, K, K // sp, [1], me * half * K, False, "af8_xq")
    nisa.core_barrier(quantized, (0, 1))
    xT = _sb((_P, T, K // _P, _P), BF16)
    for ti, (r0, nr) in enumerate(tiles):
        rows = _sb((nr, K), BF16)
        nisa.dma_copy(dst=rows, src=quantized.ap(pattern=[[K, nr], [1, K]], offset=r0 * K), name=f"af8_x{ti}", **STATIC)
        transpose_tile(rows, nr, K, xT[0:_P, ti])
    q, kv = gemm8_rows(xT, q_weight, q_scale, tiles), gemm8_rows(xT, k_weight, k_scale, tiles)
    for ti, (r0, nr) in enumerate(tiles):
        _rmsnorm_halves([q[ti], kv[ti]], norms, nr, eps)
        if me == 1:  # the last 64 columns turn
            cs, sn = _sb((_P, 32)), _sb((_P, 32))
            for t, src, name in ((cs, cos, "c"), (sn, sin, "s")):
                nisa.dma_copy(dst=t[0:nr], src=src.ap(pattern=[[32, nr], [1, 32]], offset=r0 * 32), name=f"af8_{name}{ti}", **STATIC)
            _rope_rows(kv[ti], cs[0:nr], sn[0:nr], nr, False)
        nisa.tensor_copy(dst=kv[ti][0:nr], src=_quant_tile(kv[ti][0:nr], nr, Kh))
    store_columns(qr_out, q, tiles, me * Qh, "af8_qo")
    store_columns(kv_out, kv, tiles, me * Kh, "af8_ko")
    nisa.core_barrier(qr_out, (0, 1))
    nisa.core_barrier(kv_out, (0, 1))
    return qr_out, kv_out

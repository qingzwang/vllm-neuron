# SPDX-License-Identifier: Apache-2.0
"""Small operations whose result must not depend on the number of rows in the chunk. Compiled from torch, the order of their
reductions changed with it, and the same prompt gave slightly different logits in different chunks.

Rows sit on the partitions, program p takes rows [p R / 2, (p + 1) R / 2), and every reduction is one instruction.

engram_gate_kernel, for each stream s:
    dot = sum(h_s * qk_s * key_s) / (rms(h_s) rms(key_s) sqrt(D));  gate = sigmoid(sign(dot) sqrt(max(|dot|, 1e-6)))
    out_s = h_s + gate * value
rerank_score_kernel:  s[r, c] = sum_h w[r, h] relu(q[r, h] . key[r, c])"""

import nki
import nki.isa as nisa
import nki.language as nl

from deepseek_v41_neuron.pf.kernels.lnc import sync_inputs

F32, BF16 = nl.float32, nl.bfloat16
_P = 128


def _sb(shape, dtype=F32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _row_tiles(R):
    half = R // 2
    pid = nl.program_id(0)
    base = pid * half
    return [(base + r0, min(_P, half - r0)) for r0 in range(0, half, _P)]


@nki.jit
def engram_gate_kernel(h, kv, qk, eps: float):
    """h [R, 4 D] bf16, kv [R, 5 D] bf16 (key streams | value), qk [4, D] fp32 -> [R, 4 D] bf16."""
    R, W = h.shape
    n, D = qk.shape
    KW = kv.shape[1]
    assert R % 2 == 0 and W == n * D and KW == (n + 1) * D
    sync_inputs(h, kv)
    out = nl.ndarray((R, W), dtype=BF16, buffer=nl.shared_hbm, name="eg_out")
    from deepseek_v41_neuron.pf.kernels.hc import _entry_sync
    _entry_sync(out)
    for ti, (r0, nr) in enumerate(_row_tiles(R)):
        vb = _sb((_P, D), BF16)
        nisa.dma_copy(dst=vb[0:nr], src=kv.ap(pattern=[[KW, nr], [1, D]], offset=r0 * KW + n * D), name=f"eg_v{ti}")
        vf = _sb((_P, D))
        nisa.tensor_copy(dst=vf[0:nr], src=vb[0:nr])
        for s in range(n):
            hb = _sb((_P, D), BF16)
            nisa.dma_copy(dst=hb[0:nr], src=h.ap(pattern=[[W, nr], [1, D]], offset=r0 * W + s * D), name=f"eg_h{ti}_{s}")
            kb = _sb((_P, D), BF16)
            nisa.dma_copy(dst=kb[0:nr], src=kv.ap(pattern=[[KW, nr], [1, D]], offset=r0 * KW + s * D),
                          name=f"eg_k{ti}_{s}")
            qs = _sb((_P, D))
            nisa.dma_copy(dst=qs, src=qk.ap(pattern=[[0, _P], [1, D]], offset=s * D), name=f"eg_q{ti}_{s}")
            hf = _sb((_P, D))
            nisa.tensor_copy(dst=hf[0:nr], src=hb[0:nr])
            kf = _sb((_P, D))
            nisa.tensor_copy(dst=kf[0:nr], src=kb[0:nr])
            t = _sb((_P, D))
            a = _sb((_P, 1))
            nisa.tensor_tensor(dst=t[0:nr], data1=hf[0:nr], data2=hf[0:nr], op=nl.multiply)
            nisa.tensor_reduce(dst=a[0:nr], op=nl.add, data=t[0:nr], axis=1, keepdims=True)
            b = _sb((_P, 1))
            nisa.tensor_tensor(dst=t[0:nr], data1=kf[0:nr], data2=kf[0:nr], op=nl.multiply)
            nisa.tensor_reduce(dst=b[0:nr], op=nl.add, data=t[0:nr], axis=1, keepdims=True)
            c = _sb((_P, 1))
            nisa.tensor_tensor(dst=t[0:nr], data1=hf[0:nr], data2=qs[0:nr], op=nl.multiply)
            nisa.tensor_tensor(dst=t[0:nr], data1=t[0:nr], data2=kf[0:nr], op=nl.multiply)
            nisa.tensor_reduce(dst=c[0:nr], op=nl.add, data=t[0:nr], axis=1, keepdims=True)
            # rstd = rsqrt(a / D + eps) * rsqrt(b / D + eps); dot = c * rstd * D^-0.5
            nisa.tensor_scalar(dst=a[0:nr], data=a[0:nr], op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=eps)
            nisa.activation(dst=a[0:nr], op=nl.rsqrt, data=a[0:nr])
            nisa.tensor_scalar(dst=b[0:nr], data=b[0:nr], op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=eps)
            nisa.activation(dst=b[0:nr], op=nl.rsqrt, data=b[0:nr])
            nisa.tensor_tensor(dst=a[0:nr], data1=a[0:nr], data2=b[0:nr], op=nl.multiply)
            nisa.tensor_tensor(dst=c[0:nr], data1=c[0:nr], data2=a[0:nr], op=nl.multiply)
            nisa.tensor_scalar(dst=c[0:nr], data=c[0:nr], op0=nl.multiply, operand0=float(D) ** -0.5)
            # gate = sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6)))  (sign(+-0) = +1, as copysign of +0)
            g = _sb((_P, 1))
            nisa.activation(dst=g[0:nr], op=nl.abs, data=c[0:nr])
            nisa.tensor_scalar(dst=g[0:nr], data=g[0:nr], op0=nl.maximum, operand0=1e-6)
            nisa.activation(dst=g[0:nr], op=nl.sqrt, data=g[0:nr])
            sg = _sb((_P, 1))
            nisa.tensor_scalar(dst=sg[0:nr], data=c[0:nr], op0=nl.greater_equal, operand0=0.0, op1=nl.multiply,
                               operand1=2.0)
            nisa.tensor_scalar(dst=sg[0:nr], data=sg[0:nr], op0=nl.subtract, operand0=1.0)
            nisa.tensor_tensor(dst=g[0:nr], data1=g[0:nr], data2=sg[0:nr], op=nl.multiply)
            nisa.activation(dst=g[0:nr], op=nl.sigmoid, data=g[0:nr])
            # out_s = bf16(hf + gate * value)
            nisa.scalar_tensor_tensor(dst=t[0:nr], data=vf[0:nr], op0=nl.multiply, operand0=g[0:nr], op1=nl.add,
                                      operand1=hf[0:nr])
            ob = _sb((_P, D), BF16)
            nisa.tensor_copy(dst=ob[0:nr], src=t[0:nr])
            nisa.dma_copy(dst=out.ap(pattern=[[W, nr], [1, D]], offset=r0 * W + s * D), src=ob[0:nr], name=f"eg_o{ti}_{s}")
    nisa.core_barrier(out, (0, 1))
    return out


@nki.jit
def rerank_score_kernel(q, kc, w):
    """q [R, H, 128] bf16, kc [R, C, 128] bf16, w [R, H] fp32 -> s [R, C] fp32 (one row at a time: C on partitions)."""
    R, H, Dk = q.shape
    C = kc.shape[1]
    assert R % 2 == 0 and Dk == _P and C % _P == 0 and H <= _P
    sync_inputs(q, kc, w)
    out = nl.ndarray((R, C), dtype=F32, buffer=nl.shared_hbm, name="rr_out")
    from deepseek_v41_neuron.pf.kernels.hc import _entry_sync
    _entry_sync(out)
    half = R // 2
    pid = nl.program_id(0)
    for i in range(half):
        r = pid * half + i
        qb = _sb((H, Dk), BF16)
        nisa.dma_copy(dst=qb, src=q.ap(pattern=[[Dk, H], [1, Dk]], offset=r * H * Dk), name=f"rr_q{i}")
        tq = nl.ndarray((_P, H), dtype=BF16, buffer=nl.psum)
        nisa.nc_transpose(dst=tq[0:_P, 0:H], data=qb[0:H, 0:Dk])
        qT = _sb((_P, H), BF16)
        nisa.tensor_copy(dst=qT, src=tq)
        wb = _sb((_P, H))
        nisa.dma_copy(dst=wb, src=w.ap(pattern=[[0, _P], [1, H]], offset=r * H), name=f"rr_w{i}")
        for ct in range(C // _P):
            kb = _sb((_P, Dk), BF16)
            nisa.dma_copy(dst=kb, src=kc.ap(pattern=[[Dk, _P], [1, Dk]], offset=(r * C + ct * _P) * Dk), name=f"rr_k{i}_{ct}")
            tk = nl.ndarray((_P, _P), dtype=BF16, buffer=nl.psum)
            nisa.nc_transpose(dst=tk, data=kb)
            kT = _sb((_P, _P), BF16)
            nisa.tensor_copy(dst=kT, src=tk)
            d = nl.ndarray((_P, H), dtype=F32, buffer=nl.psum)
            nisa.nc_matmul(dst=d[0:_P, 0:H], stationary=kT[0:_P, 0:_P], moving=qT[0:_P, 0:H])  # [c, h] = kc_c . q_h
            e = _sb((_P, H))
            nisa.activation(dst=e, op=nl.relu, data=d)
            nisa.tensor_tensor(dst=e, data1=e, data2=wb, op=nl.multiply)
            sc = _sb((_P, 1))
            nisa.tensor_reduce(dst=sc, op=nl.add, data=e, axis=1, keepdims=True)
            nisa.dma_copy(dst=out.ap(pattern=[[1, _P], [1, 1]], offset=r * C + ct * _P), src=sc, name=f"rr_o{i}_{ct}")
    nisa.core_barrier(out, (0, 1))
    return out


@nki.jit
def rmsnorm_rows_kernel(x, w, eps: float):
    """ops.rmsnorm on rows (L20's compressor norms, A1): x [R, N] bf16, w [1, N] fp32 -> bf16(w * x * rsqrt(mean(x^2) +
    eps)) [R, N]; the sum is one DVE reduce along the free axis (row-count free)."""
    R, N = x.shape
    assert R % 2 == 0
    sync_inputs(x)
    out = nl.ndarray((R, N), dtype=BF16, buffer=nl.shared_hbm, name="rn_out")
    from deepseek_v41_neuron.pf.kernels.hc import _entry_sync
    _entry_sync(out)
    wb = _sb((_P, N))
    nisa.dma_copy(dst=wb, src=w.ap(pattern=[[0, _P], [1, N]], offset=0), name="rn_w")
    for ti, (r0, nr) in enumerate(_row_tiles(R)):
        xb = _sb((_P, N), BF16)
        nisa.dma_copy(dst=xb[0:nr], src=x.ap(pattern=[[N, nr], [1, N]], offset=r0 * N), name=f"rn_x{ti}")
        xf = _sb((_P, N))
        nisa.tensor_copy(dst=xf[0:nr], src=xb[0:nr])
        t = _sb((_P, N))
        nisa.tensor_tensor(dst=t[0:nr], data1=xf[0:nr], data2=xf[0:nr], op=nl.multiply)
        v = _sb((_P, 1))
        nisa.tensor_reduce(dst=v[0:nr], op=nl.add, data=t[0:nr], axis=1, keepdims=True)
        nisa.tensor_scalar(dst=v[0:nr], data=v[0:nr], op0=nl.multiply, operand0=1.0 / N, op1=nl.add, operand1=eps)
        nisa.activation(dst=v[0:nr], op=nl.rsqrt, data=v[0:nr])
        nisa.tensor_scalar(dst=t[0:nr], data=xf[0:nr], op0=nl.multiply, operand0=v[0:nr])
        nisa.tensor_tensor(dst=t[0:nr], data1=t[0:nr], data2=wb[0:nr], op=nl.multiply)
        ob = _sb((_P, N), BF16)
        nisa.tensor_copy(dst=ob[0:nr], src=t[0:nr])
        nisa.dma_copy(dst=out.ap(pattern=[[N, nr], [1, N]], offset=r0 * N), src=ob[0:nr], name=f"rn_o{ti}")
    nisa.core_barrier(out, (0, 1))
    return out

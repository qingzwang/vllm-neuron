# SPDX-License-Identifier: Apache-2.0
"""MoE gate on the prefill rows (NKI, LNC2: program p takes rows [p R/2, (p+1) R/2)), as ops.route:

    s = sqrt(softplus(x.float() @ gate_w))        gate_w [5120, 384] fp32 (PE fp32 GEMM over bf16-exact x)
    idx = top-6 of (s + gate_b) (descending; nisa.max8 + nc_find_index8)
    w = s[idx] / (sum + 1e-20) * route_scale
-> w [R, 6] fp32, idx [R, 6] int32. softplus(z) = log(1 + exp(z)) for z <= 20, z above (torch's threshold).
"""
import nki
import nki.isa as nisa
import nki.language as nl

from deepseek_v41_neuron.pf.kernels.lnc import sync_inputs

F32, BF16, I32, U32 = nl.float32, nl.bfloat16, nl.int32, nl.uint32
_P = 128
TOPK = 6


def _sb(shape, dtype=F32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


@nki.jit
def route_kernel(x, gate_w, gate_b, route_scale: float):
    """x [R, K] bf16, gate_w [K, E] fp32 (or bf16: a bf16 PE GEMM, fp32 accumulation; bf16-exact weights give the same
    products), gate_b [1, E] fp32 -> w [R, 6] fp32, idx [R, 6] int32."""
    R, K = x.shape
    E = gate_w.shape[1]
    KT = K // _P
    assert R % 2 == 0 and K % _P == 0 and E * 4 <= 2048
    sync_inputs(x)
    w_out = nl.ndarray((R, TOPK), dtype=F32, buffer=nl.shared_hbm, name="route_w_out")
    i_out = nl.ndarray((R, TOPK), dtype=I32, buffer=nl.shared_hbm, name="route_i_out")
    from deepseek_v41_neuron.pf.kernels.hc import _entry_sync
    _entry_sync(w_out, i_out)
    wdt = gate_w.dtype
    gw = _sb((_P, KT, E), wdt)
    nisa.dma_copy(dst=gw, src=gate_w.ap(pattern=[[E, _P], [_P * E, KT], [1, E]], offset=0), name="rt_gw")
    gb = _sb((_P, E))
    nisa.dma_copy(dst=gb, src=gate_b.ap(pattern=[[0, _P], [1, E]], offset=0), name="rt_gb")
    half = R // 2
    pid = nl.program_id(0)
    for ti, r0l in enumerate(range(0, half, _P)):
        r0 = pid * half + r0l
        nr = min(_P, half - r0l)
        xt = _sb((_P, K), BF16)
        nisa.dma_copy(dst=xt[0:nr], src=x.ap(pattern=[[K, nr], [1, K]], offset=r0 * K), name=f"rt_x{ti}")
        ps = nl.ndarray((_P, E), dtype=F32, buffer=nl.psum)
        for kc in range(KT):
            tp = nl.ndarray((_P, _P), dtype=BF16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp[0:_P, 0:nr], data=xt[0:nr, kc * _P:(kc + 1) * _P])
            xT = _sb((_P, _P), BF16 if wdt == BF16 else F32)
            nisa.tensor_copy(dst=xT[0:_P, 0:nr], src=tp[0:_P, 0:nr])
            nisa.nc_matmul(dst=ps[0:nr, 0:E], stationary=xT[0:_P, 0:nr], moving=gw[0:_P, kc, 0:E])
        z = _sb((_P, E))
        nisa.tensor_copy(dst=z[0:nr], src=ps[0:nr])
        # softplus with torch's threshold 20: log(1 + exp(min(z, 20))) + relu(z - 20)
        zc = _sb((_P, E))
        nisa.tensor_scalar(dst=zc[0:nr], data=z[0:nr], op0=nl.minimum, operand0=20.0)
        nisa.activation(dst=zc[0:nr], op=nl.exp, data=zc[0:nr])
        nisa.tensor_scalar(dst=zc[0:nr], data=zc[0:nr], op0=nl.add, operand0=1.0)
        nisa.activation(dst=zc[0:nr], op=nl.log, data=zc[0:nr])
        hi = _sb((_P, E))
        nisa.tensor_scalar(dst=hi[0:nr], data=z[0:nr], op0=nl.add, operand0=-20.0, op1=nl.maximum, operand1=0.0)
        nisa.tensor_tensor(dst=zc[0:nr], data1=zc[0:nr], data2=hi[0:nr], op=nl.add)
        s = _sb((_P, E))
        nisa.activation(dst=s[0:nr], op=nl.sqrt, data=zc[0:nr])
        sb = _sb((_P, E))
        nisa.tensor_tensor(dst=sb[0:nr], data1=s[0:nr], data2=gb[0:nr], op=nl.add)
        v8 = _sb((_P, 8))
        nisa.max8(dst=v8[0:nr], src=sb[0:nr])
        i8 = _sb((_P, 8), U32)
        nisa.nc_find_index8(dst=i8[0:nr], data=sb[0:nr], vals=v8[0:nr])
        # w_k = s at the k-th winner: sum(s * (sb == v_k))
        wk = _sb((_P, TOPK))
        m = _sb((_P, E))
        for k in range(TOPK):
            nisa.tensor_scalar(dst=m[0:nr], data=sb[0:nr], op0=nl.equal, operand0=v8[0:nr, k:k + 1])
            nisa.tensor_tensor(dst=m[0:nr], data1=m[0:nr], data2=s[0:nr], op=nl.multiply)
            nisa.tensor_reduce(dst=wk[0:nr, k:k + 1], op=nl.add, data=m[0:nr], axis=1, keepdims=True)
        tot = _sb((_P, 1))
        nisa.tensor_reduce(dst=tot[0:nr], op=nl.add, data=wk[0:nr], axis=1, keepdims=True)
        nisa.tensor_scalar(dst=tot[0:nr], data=tot[0:nr], op0=nl.add, operand0=1e-20)
        nisa.reciprocal(dst=tot[0:nr], data=tot[0:nr])
        nisa.tensor_scalar(dst=wk[0:nr], data=wk[0:nr], op0=nl.multiply, operand0=tot[0:nr], op1=nl.multiply,
                           operand1=route_scale)
        ii = _sb((_P, TOPK), I32)
        nisa.tensor_copy(dst=ii[0:nr], src=i8[0:nr, 0:TOPK])
        nisa.dma_copy(dst=w_out.ap(pattern=[[TOPK, nr], [1, TOPK]], offset=r0 * TOPK), src=wk[0:nr], name=f"rt_w{ti}")
        nisa.dma_copy(dst=i_out.ap(pattern=[[TOPK, nr], [1, TOPK]], offset=r0 * TOPK), src=ii[0:nr], name=f"rt_i{ti}")
    nisa.core_barrier(w_out, (0, 1))
    nisa.core_barrier(i_out, (0, 1))
    return w_out, i_out

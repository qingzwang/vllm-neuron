# SPDX-License-Identifier: Apache-2.0
"""Engram (layers 1 and 14) on residual tiles (inference/model.py Engram.forward).

engram_kernel.py looks up the 24 table rows of each token row, emb [2, 24 * 256] bf16 on a rank. Here:

    kv    = wkv(act_quant(emb))              [rows, 5 * 5120] bf16 (4 keys, 1 value); lane-split over the chip
    for each hc copy k (streams_k, fp32):
        dot_k  = sum_d h_k * (q_w k_w)_k * key_k * rsqrt(mean h_k^2 + eps) * rsqrt(mean key_k^2 + eps) / sqrt(5120)
        gate_k = sigmoid(sign(dot_k) * sqrt(max(|dot_k|, 1e-6)))
        h_k   += gate_k * value                (fp32, rounded once to bf16)
"""

import nki.isa as nisa
import nki.language as nl
import nki.collectives as ncc
from nki.collectives import ReplicaGroup

from . import fq

P_MAX = 128
H = 5120
H1 = H // P_MAX
ROWS = 8
T_SHARD = 2
LANES = 8
EMB = 24 * 256  # 6144
KE = EMB // P_MAX  # 48
NKV = 5 * H  # 25600
NL = NKV // LANES  # 3200 columns per lane
_DMA = {"dge_mode": nisa.dge_mode.none}
_PIPE = 24


def _sb(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def engram(emb_rows: nl.NkiTensor, wkv: nl.NkiTensor, chip_group: ReplicaGroup):
    """emb_rows [2, 6144] bf16 HBM (this rank's rows), wkv [2, 128, 48, 3200] bf16 HBM (its two lanes, k = c * 128 + p,
    columns lane * 3200 ..) -> the keys and values of the slot's 8 rows, [8, 25600] bf16 private HBM."""
    prg = nl.program_id(0)
    # 1. the slot's 8 embedding rows, act-quantized (the FP8 Linear quantizes its input), feature-major
    eo = _sb((T_SHARD, EMB), nl.bfloat16)
    nisa.dma_copy(dst=eo, src=emb_rows, **_DMA)
    eq = fq.fq_fp8_block(eo, 32)
    ea = _sb((ROWS, EMB), nl.bfloat16)
    ncc.all_gather(srcs=[eq], dsts=[ea], replica_group=chip_group, collective_dim=0)
    pst = nl.ndarray((P_MAX, KE, ROWS), dtype=nl.bfloat16, buffer=nl.psum)
    for c in range(KE):
        nisa.nc_transpose(dst=pst[0:P_MAX, c, 0:ROWS], data=ea[0:ROWS, c * P_MAX:(c + 1) * P_MAX])
    et = _sb((P_MAX, KE, ROWS), nl.bfloat16)
    nisa.tensor_copy(dst=et, src=pst)
    # 2. this lane's 3200 output columns for the 8 rows
    lane = _sb((ROWS, NL), nl.bfloat16)
    c0 = 0
    while c0 < NL:
        cw = min(512, NL - c0)
        w = _sb((P_MAX, KE, 512), nl.bfloat16)  # streamed by column tile (the whole slice exceeds SBUF)
        nisa.dma_copy(dst=w[0:P_MAX, 0:KE, 0:cw], src=wkv[prg, 0:P_MAX, 0:KE, c0:c0 + cw], **_DMA)
        ps = nl.ndarray((ROWS, 512), dtype=nl.float32, buffer=nl.psum)
        for c in range(KE):
            nisa.nc_matmul(dst=ps[0:ROWS, 0:cw], stationary=et[0:P_MAX, c, 0:ROWS], moving=w[0:P_MAX, c, 0:cw],
                           accumulate=(c > 0))
        nisa.tensor_copy(dst=lane[0:ROWS, c0:c0 + cw], src=ps[0:ROWS, 0:cw])
        c0 += cw
    # 3. all lanes' columns on every lane, then this rank's rows to HBM (lane-major = column order)
    pair = _sb((ROWS, 2, NL), nl.bfloat16)
    nisa.tensor_copy(dst=pair[0:ROWS, prg, 0:NL], src=lane)
    nisa.sendrecv(src=lane, dst=pair[0:ROWS, 1 - prg, 0:NL], send_to_rank=1 - prg, recv_from_rank=1 - prg,
                  pipe_id=_PIPE)
    full = _sb((ROWS, 4, 2, NL), nl.bfloat16)
    ncc.all_gather(srcs=[pair.reshape((ROWS, 2 * NL))], dsts=[full.reshape((ROWS, 8 * NL))],
                   replica_group=chip_group, collective_dim=1)
    kv_hbm = nl.ndarray((ROWS, NKV), dtype=nl.bfloat16, buffer=nl.private_hbm)
    nisa.dma_copy(dst=kv_hbm, src=full.reshape((ROWS, NKV)))
    return kv_hbm


def engram_apply(tiles: list, kv_hbm: nl.NkiTensor, own_row0: int, qk_w: nl.NkiTensor, eps: float) -> list:
    """The gating of the 4 stream tiles [P, 2, H1], for this rank's 2 rows (gathered rows own_row0, own_row0 + 1 of kv_hbm [8, 25600] bf16)."""
    n = len(tiles)
    _, T, h1 = tiles[0].shape
    # key copies and value as residual tiles: tile[p, t, j] = row[t, base + p * H1 + j]
    kt = _sb((P_MAX, n + 1, T, h1))
    for k in range(n + 1):
        tmp = _sb((P_MAX, T, h1), nl.bfloat16)
        nisa.dma_copy(dst=tmp, src=kv_hbm.ap(pattern=[[h1, P_MAX], [NKV, T], [1, h1]], offset=own_row0 * NKV + k * H),
                      **_DMA)
        nisa.tensor_copy(dst=kt[0:P_MAX, k, 0:T, 0:h1], src=tmp)
    w = _sb((P_MAX, n, h1))
    nisa.dma_copy(dst=w, src=qk_w.ap(pattern=[[h1, P_MAX], [H, n], [1, h1]], offset=0), **_DMA)
    # per-partition partials: [p, t, k, 0] = sum h^2, [.., 1] = sum key^2, [.., 2] = sum h w key
    part = _sb((P_MAX, T, n, 3))
    hf = []
    for k in range(n):
        h = _sb((P_MAX, T, h1))
        nisa.tensor_copy(dst=h, src=tiles[k])
        hf.append(h)
        for t in range(T):
            sq = _sb((P_MAX, h1))
            nisa.activation(dst=sq, op=nl.square, data=h[0:P_MAX, t, 0:h1], reduce_op=nl.add,
                            reduce_res=part[0:P_MAX, t, k, 0:1])
            nisa.activation(dst=sq, op=nl.square, data=kt[0:P_MAX, k, t, 0:h1], reduce_op=nl.add,
                            reduce_res=part[0:P_MAX, t, k, 1:2])
            prod = _sb((P_MAX, h1))
            nisa.tensor_tensor(dst=prod, data1=h[0:P_MAX, t, 0:h1], data2=w[0:P_MAX, k, 0:h1], op=nl.multiply)
            nisa.tensor_tensor(dst=prod, data1=prod, data2=kt[0:P_MAX, k, t, 0:h1], op=nl.multiply)
            nisa.tensor_reduce(dst=part[0:P_MAX, t, k, 2:3], op=nl.add, data=prod, axis=1)
    ones = _sb((P_MAX, P_MAX))
    nisa.memset(dst=ones, value=1.0)
    tot_ps = nl.ndarray((P_MAX, T * n * 3), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=tot_ps, stationary=ones, moving=part.reshape((P_MAX, T * n * 3)))
    tot = _sb((P_MAX, T, n, 3))
    nisa.tensor_copy(dst=tot.reshape((P_MAX, T * n * 3)), src=tot_ps)
    # rstd products and the gate (every partition holds the same values)
    r = _sb((P_MAX, T, n, 2))
    nisa.tensor_scalar(dst=r, data=tot[0:P_MAX, 0:T, 0:n, 0:2], op0=nl.multiply, operand0=1.0 / H, op1=nl.add,
                       operand1=eps)
    nisa.activation(dst=r, op=nl.rsqrt, data=r)
    dot = _sb((P_MAX, T, n, 1))
    nisa.tensor_tensor(dst=dot, data1=tot[0:P_MAX, 0:T, 0:n, 2:3], data2=r[0:P_MAX, 0:T, 0:n, 0:1], op=nl.multiply)
    nisa.tensor_tensor(dst=dot, data1=dot, data2=r[0:P_MAX, 0:T, 0:n, 1:2], op=nl.multiply)
    nisa.tensor_scalar(dst=dot, data=dot, op0=nl.multiply, operand0=float(H) ** -0.5)
    a = _sb((P_MAX, T, n, 1))
    nisa.activation(dst=a, op=nl.abs, data=dot)
    nisa.tensor_scalar(dst=a, data=a, op0=nl.maximum, operand0=1e-6)
    nisa.activation(dst=a, op=nl.sqrt, data=a)
    sg = _sb((P_MAX, T, n, 1))  # sign(dot) as +-1: 2 * (dot >= 0) - 1
    nisa.tensor_scalar(dst=sg, data=dot, op0=nl.greater_equal, operand0=0.0, op1=nl.multiply, operand1=2.0)
    nisa.tensor_scalar(dst=sg, data=sg, op0=nl.subtract, operand0=1.0)
    nisa.tensor_tensor(dst=a, data1=a, data2=sg, op=nl.multiply)
    gate = _sb((P_MAX, T, n, 1))
    nisa.activation(dst=gate, op=nl.sigmoid, data=a)
    out = []
    for k in range(n):
        acc = _sb((P_MAX, T, h1))
        for t in range(T):
            nisa.scalar_tensor_tensor(dst=acc[0:P_MAX, t, 0:h1], data=kt[0:P_MAX, n, t, 0:h1], op0=nl.multiply,
                                      operand0=gate[0:P_MAX, t, k, 0:1], op1=nl.add, operand1=hf[k][0:P_MAX, t, 0:h1])
        new = _sb((P_MAX, T, h1), nl.bfloat16)
        nisa.tensor_copy(dst=new, src=acc)
        out.append(new)
    return out



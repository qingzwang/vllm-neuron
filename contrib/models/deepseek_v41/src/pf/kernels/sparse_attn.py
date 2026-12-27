# SPDX-License-Identifier: Apache-2.0
"""DSv4.1 sparse MQA prefill attention (Trn2, LNC2), derived from the GLM-5.2 bf16 sparse_mla_prefill kernel.

Each query (64 heads x 512) attends to K = 640 keys: 128 window rows of `win` [W, 512] (key slots 0..127) and 512
compressed rows of `comp` [C, 512] (slots 128..639). K = V = the 512-dim row (RoPE already inside; the caller undoes
the query RoPE on the output). Per-head attention sink in the softmax denominator:

    s[q, h, k] = (q[q, h] . kv[k]) * scale   (fp32)     (invalid key: -1e30)
    o[q, h]    = sum_k bf16(exp(s - m) / (sum_k exp(s - m) + exp(sink_h - m))) kv[k]    (m = max(max_k s, sink_h))

Inputs
    q     [R, 64, 512] bf16          sel  [R, 640] int32 (row of each slot in its source, -1 none; validity only)
    win   [W, 512] bf16              goff [R, 128, 5] int32 gather offsets (host/XLA-built from sel, see gather_offsets;
    comp  [C, 512] bf16                    invalid slots point past both sources so the DMA skips them)
    sinks [128] fp32 (the 64 head sinks, twice: the two queries of a group), softmax_scale float.
Output [R, 64, 512] bf16. R % 4 == 0.

Schedule (as GLM): the two LNC programs take half of the queries each; queries in groups of 2 (two PE column bands);
stage A (QK + bias), S (softmax) and B (PV) pipelined; the gathers of each query run 2 queries ahead.
"""
import nki.isa as nisa
import nki.language as nl

import torch

_P = 128
_LNC = 2
_D = 512
_NLB = _D // _P  # 4 feature blocks
_SUBS = ((0, 4), (4, 1))  # QK sub-tiles (first key tile, tiles)
_SUM_FLOOR = 1.0e-30
SAFE_BARRIERS = True
_NKT = 5  # key tiles of 128: 1 window + 4 compressed
_K = _NKT * _P
_MASK = -1.0e30
_MAX_FLOOR = -1.0e20
_GROUP = 2
_LOOKAHEAD = 2
_NBUF = _LOOKAHEAD + 2 * _GROUP
OOB = float((1 << 24) - 1)


def gather_offsets(sel: torch.Tensor) -> torch.Tensor:
    """[R, 640] int32 (-1 none) -> [R, 128, 5] int32 DMA offsets (torch, XLA-lowerable).

    A batched indirect gather of NT rows a partition reads its [128, NT] offsets column-major and writes rows in
    order: gathered[p, t] gets V[(p NT + t) % 128, (p NT + t) // 128]. We want gathered[p, t] = key 128 (t0 + t) + p:
    window (t0 0, NT 1): V[p, 0] = sel[p]; compressed (t0 1, NT 4): V[r, c] = sel[128 (1 + r % 4) + 32 c + r // 4]."""
    r = torch.arange(128)
    c = torch.arange(4)
    comp_idx = 128 * (1 + (r[:, None] % 4)) + 32 * c[None, :] + r[:, None] // 4  # [128, 4]
    perm = torch.cat([r[:, None], comp_idx], 1).reshape(-1).to(sel.device)  # [640]
    safe = torch.where(sel >= 0, sel, torch.full_like(sel, int(OOB)))
    return safe.index_select(1, perm).view(sel.shape[0], 128, 5)


_F32, _I32 = nl.float32, nl.int32


def _sbt(shape, dtype=_F32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _rope_rows(o_bf, cos_sb, sin_sb, rows, inverse):
    """In place on SBUF bf16 o_bf [rows, D]: RoPE of the last 64 channels (interleaved pairs; fp32 math, bf16
    out, as model.apply_rotary_emb). cos_sb / sin_sb fp32 [rows, 32]."""
    h = 32
    D = o_bf.shape[1]
    tail = o_bf[0:rows, D - 64:D].reshape((rows, h, 2))
    a = _sbt((rows, h))
    b = _sbt((rows, h))
    nisa.tensor_copy(dst=a, src=tail[0:rows, 0:h, 0])
    nisa.tensor_copy(dst=b, src=tail[0:rows, 0:h, 1])
    t1 = _sbt((rows, h))
    t2 = _sbt((rows, h))
    ra = _sbt((rows, h))
    rbv = _sbt((rows, h))
    # forward: (a c - b s, a s + b c); inverse: (a c + b s, b c - a s)
    nisa.tensor_tensor(dst=t1, data1=a, data2=cos_sb, op=nl.multiply)
    nisa.tensor_tensor(dst=t2, data1=b, data2=sin_sb, op=nl.multiply)
    nisa.tensor_tensor(dst=ra, data1=t1, data2=t2, op=nl.add if inverse else nl.subtract)
    nisa.tensor_tensor(dst=t1, data1=b, data2=cos_sb, op=nl.multiply)
    nisa.tensor_tensor(dst=t2, data1=a, data2=sin_sb, op=nl.multiply)
    nisa.tensor_tensor(dst=rbv, data1=t1, data2=t2, op=nl.subtract if inverse else nl.add)
    nisa.tensor_copy(dst=tail[0:rows, 0:h, 0], src=ra)
    nisa.tensor_copy(dst=tail[0:rows, 0:h, 1], src=rbv)


def _epilogue(o_bf, cos_sb, sin_sb, rows):
    """In place on SBUF bf16 o_bf [rows, 512]: the inverse RoPE of the last 64 channels then the reference
    act_quant (e4m3fn, ue8m0 block 32) of every row. cos_sb / sin_sb: fp32 [rows, 32] (the row's query position)."""
    _rope_rows(o_bf, cos_sb, sin_sb, rows, True)
    # act_quant of each row: 16 blocks of 32
    nb, blk = _D // 32, 32
    xf = _sbt((rows, nb, blk))
    nisa.tensor_copy(dst=xf.reshape((rows, _D)), src=o_bf[0:rows, 0:_D])
    ab = _sbt((rows, nb, blk))
    nisa.activation(dst=ab, op=nl.abs, data=xf)
    amax = _sbt((rows, nb, 1))
    nisa.tensor_reduce(dst=amax, op=nl.maximum, data=ab, axis=2, keepdims=True)
    nisa.tensor_scalar(dst=amax, data=amax, op0=nl.maximum, operand0=1e-4, op1=nl.multiply, operand1=1.0 / 448.0)
    sc = _sbt((rows, nb, 1))
    nisa.tensor_scalar(dst=sc.view(_I32), data=amax.view(_I32), op0=nl.bitwise_and, operand0=0x7F800000)
    man = _sbt((rows, nb, 1), _I32)
    nisa.tensor_scalar(dst=man, data=amax.view(_I32), op0=nl.bitwise_and, operand0=0x7FFFFF)
    nz = _sbt((rows, nb, 1))
    nisa.tensor_scalar(dst=nz, data=man, op0=nl.greater, operand0=0.0, op1=nl.add, operand1=1.0)
    nisa.tensor_tensor(dst=sc, data1=sc, data2=nz, op=nl.multiply)
    inv = _sbt((rows, nb, 1))
    nisa.reciprocal(dst=inv, data=sc)
    v = _sbt((rows, nb, blk))
    nisa.tensor_tensor(dst=v, data1=xf, data2=inv.broadcast(2, blk), op=nl.multiply)
    lo = _sbt((rows, nb, blk))
    nisa.tensor_scalar(dst=lo, data=v, op0=nl.minimum, operand0=239.0, op1=nl.maximum, operand1=-239.0)
    q8 = _sbt((rows, nb, blk), nl.float8_e4m3)
    nisa.tensor_copy(dst=q8, src=lo)
    qlo = _sbt((rows, nb, blk))
    nisa.tensor_copy(dst=qlo, src=q8)
    hi = _sbt((rows, nb, blk))
    nisa.tensor_scalar(dst=hi, data=v, op0=nl.multiply, operand0=0.5)
    nisa.tensor_copy(dst=q8, src=hi)
    qhi = _sbt((rows, nb, blk))
    nisa.tensor_copy(dst=qhi, src=q8)
    nisa.tensor_scalar(dst=qhi, data=qhi, op0=nl.multiply, operand0=2.0)
    m = _sbt((rows, nb, blk))
    nisa.activation(dst=m, op=nl.abs, data=v)
    nisa.tensor_scalar(dst=m, data=m, op0=nl.less, operand0=240.0)
    nisa.tensor_tensor(dst=qlo, data1=qlo, data2=qhi, op=nl.subtract)
    nisa.tensor_tensor(dst=qlo, data1=qlo, data2=m, op=nl.multiply)
    nisa.tensor_tensor(dst=qlo, data1=qlo, data2=qhi, op=nl.add)
    nisa.tensor_tensor(dst=o_bf.reshape((rows, nb, blk)), data1=qlo, data2=sc.broadcast(2, blk), op=nl.multiply)

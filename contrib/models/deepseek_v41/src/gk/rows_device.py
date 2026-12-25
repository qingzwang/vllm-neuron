# SPDX-License-Identifier: Apache-2.0
"""A step's token rows, built on the device: ids, embeddings and n-gram windows.

The host gives an id, or says where it is: an index into the previous step's drafts or tokens, which it may not have read
yet. Embeddings come from the vocabulary's 64 parts: every rank gathers the rows it has, zeros for the others, and a
reduce-scatter gives each rank its own 2 rows."""

import nki.isa as nisa
import nki.language as nl
import nki.collectives as ncc

P = 128
NSLOT = 16
ROWS = 8
NBLK = 5
H = 5120
V_S = 2020
_DMA = {"dge_mode": nisa.dge_mode.none}
# The fp32 -> uint32 value casts that build an indirect DMA's vector offsets are pinned to the Vector engine (the
# compiler otherwise puts them on GpSimd in one of the two programs, right before the gather reads them).
_VEC = {"engine": nisa.engine.vector}
# shared-HBM names must be the same in both programs' traces: unique_name's counter is reset for each
from deepseek_v41_neuron.gk.nk import unique_name as _uname  # noqa: E402


def _sb(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def verify_row_ids(host_ids, didx, drafts):
    """host_ids [128, 1] fp32, didx [128, 1] int32 (draft index of the row, -1: host id), drafts [16, 5] fp32 HBM ->
    ids [128, 1] fp32 SBUF (exact token ids)."""
    h = _sb((P, 1))
    nisa.dma_copy(dst=h, src=host_ids, **_DMA)
    di = _sb((P, 1), nl.int32)
    nisa.dma_copy(dst=di, src=didx, **_DMA)
    df = _sb((P, 1))
    nisa.tensor_copy(dst=df, src=di)
    use = _sb((P, 1))
    nisa.tensor_scalar(dst=use, data=df, op0=nl.greater_equal, operand0=0.0)
    # flat offset s * 5 + max(didx, 0): s = partition // 8 (an exact shift)
    pi = _sb((P, 1), nl.int32)
    nisa.iota(dst=pi, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    si = _sb((P, 1), nl.int32)
    nisa.tensor_scalar(dst=si, data=pi, op0=nl.right_shift, operand0=3)
    slf = _sb((P, 1))
    nisa.tensor_copy(dst=slf, src=si)
    off = _sb((P, 1))
    nisa.tensor_scalar(dst=off, data=df, op0=nl.maximum, operand0=0.0)
    nisa.scalar_tensor_tensor(dst=off, data=slf, op0=nl.multiply, operand0=float(NBLK), op1=nl.add, operand1=off)
    ou = _sb((P, 1), nl.uint32)
    nisa.tensor_copy(dst=ou, src=off, **_VEC)
    g = _sb((P, 1))
    nisa.dma_copy(dst=g, src=drafts.reshape((NSLOT * NBLK, 1)).ap(pattern=[[1, P], [1, 1]], offset=0, vector_offset=ou[0:P, 0:1],
                                                                 indirect_dim=0))
    ids = _sb((P, 1))
    nisa.tensor_tensor(dst=ids, data1=g, data2=h, op=nl.subtract)
    nisa.tensor_tensor(dst=ids, data1=ids, data2=use, op=nl.multiply)
    nisa.tensor_tensor(dst=ids, data1=ids, data2=h, op=nl.add)
    return ids


def host_row_ids(host_ids):
    """host_ids [128, 1] fp32 HBM -> ids [128, 1] fp32 SBUF."""
    h = _sb((P, 1))
    nisa.dma_copy(dst=h, src=host_ids, **_DMA)
    return h


def token_row_ids(ids, tidx, tokens):
    """ids [128, 1] fp32 SBUF, tidx [128, 1] int32 HBM (flat row index into
    ``tokens``, -1: keep the row's id), tokens [128, 1] uint32 HBM (the previous target call's sampled tokens, its
    io_tokens buffer) -> ids [128, 1] fp32 SBUF with tokens[tidx] in the rows that have an index. The host knows which
    row of the previous step is the bonus token (the accept count) without having read that step."""
    ti = _sb((P, 1), nl.int32)
    nisa.dma_copy(dst=ti, src=tidx, **_DMA)
    tf = _sb((P, 1))
    nisa.tensor_copy(dst=tf, src=ti)
    use = _sb((P, 1))
    nisa.tensor_scalar(dst=use, data=tf, op0=nl.greater_equal, operand0=0.0)
    off = _sb((P, 1))
    nisa.tensor_scalar(dst=off, data=tf, op0=nl.maximum, operand0=0.0)
    ou = _sb((P, 1), nl.uint32)
    nisa.tensor_copy(dst=ou, src=off, **_VEC)
    gu = _sb((P, 1), nl.uint32)
    nisa.dma_copy(dst=gu, src=tokens.ap(pattern=[[1, P], [1, 1]], offset=0, vector_offset=ou[0:P, 0:1], indirect_dim=0))
    g = _sb((P, 1))
    nisa.tensor_copy(dst=g, src=gu)  # uint32 -> fp32 value cast (ids < 2^24: exact)
    out = _sb((P, 1))
    nisa.tensor_tensor(dst=out, data1=g, data2=ids, op=nl.subtract)
    nisa.tensor_tensor(dst=out, data1=out, data2=use, op=nl.multiply)
    nisa.tensor_tensor(dst=out, data1=out, data2=ids, op=nl.add)
    return out


def slot_first(ids):
    """ids [128, 1] fp32 SBUF -> [16, 1] fp32 SBUF: every slot's row 0 id (the drafter's t_a)."""
    flat = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.private_hbm, name=_uname("rw_ta"))
    nisa.dma_copy(dst=flat, src=ids, **_DMA)
    t = _sb((NSLOT, 1))
    nisa.dma_copy(dst=t, src=flat.ap(pattern=[[ROWS, NSLOT], [1, 1]], offset=0), **_DMA)
    return t


def carry_rows(prev_state, carry_host, cidx):
    """The compressor carry of this rank's slot, [3, 1, 1024] fp32 private HBM: row cidx [1, 1] int32
    (the last kept row of the previous step, known to the host from the accept count) of prev_state [3, 8, 1024] fp32
    (the previous target call's io_state buffer), or carry_host [3, 1, 1024] when cidx < 0 (the host then uploads the
    carry: an admission, a slot coming out of a hold; with an index it uploads zeros, so the sum is exact)."""
    ci = _sb((1, 1), nl.int32)
    nisa.dma_copy(dst=ci, src=cidx, **_DMA)
    cf = _sb((1, 1))
    nisa.tensor_copy(dst=cf, src=ci)
    use = _sb((1, 1))
    nisa.tensor_scalar(dst=use, data=cf, op0=nl.greater_equal, operand0=0.0)
    off = _sb((1, 1))
    nisa.tensor_scalar(dst=off, data=cf, op0=nl.maximum, operand0=0.0)
    NL, NR, W = prev_state.shape
    flat = prev_state.reshape((NL * NR, W))  # the gather's row offsets are rows of a 2D view (as the drafts' gather)
    out = nl.ndarray((NL, 1, W), dtype=nl.float32, buffer=nl.private_hbm, name=_uname("rw_carry"))
    for j in range(NL):
        oj = _sb((1, 1))
        nisa.tensor_scalar(dst=oj, data=off, op0=nl.add, operand0=float(j * NR))
        ou = _sb((1, 1), nl.uint32)
        nisa.tensor_copy(dst=ou, src=oj, **_VEC)
        d = _sb((1, W))
        nisa.dma_copy(dst=d, src=flat.ap(pattern=[[W, 1], [1, W]], offset=0, vector_offset=ou[0:1, 0:1], indirect_dim=0))
        h = _sb((1, W))
        nisa.dma_copy(dst=h, src=carry_host[j], **_DMA)
        nisa.tensor_scalar(dst=d, data=d, op0=nl.multiply, operand0=use)
        nisa.tensor_tensor(dst=d, data1=d, data2=h, op=nl.add)
        nisa.dma_copy(dst=out[j], src=d, **_DMA)
    return out


def windows(ids, tails):
    """ids [128, 1] fp32 SBUF, tails [16, 3] int32 HBM -> win [128, 4] int32 HBM (engram_kernel's eng_win).
    Both programs build the same windows in their own private HBM (no program-dependent addressing)."""
    seq = nl.ndarray((NSLOT, 3 + ROWS), dtype=nl.int32, buffer=nl.private_hbm, name=_uname("rw_seq"))
    flat = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.private_hbm, name=_uname("rw_flat"))
    tl = _sb((NSLOT, 3), nl.int32)
    nisa.dma_copy(dst=tl, src=tails, **_DMA)
    nisa.dma_copy(dst=seq[0:NSLOT, 0:3], src=tl, **_DMA)
    ii = _sb((P, 1), nl.int32)
    nisa.tensor_copy(dst=ii, src=ids)
    nisa.dma_copy(dst=flat, src=ii, **_DMA)
    fs = _sb((NSLOT, ROWS), nl.int32)
    nisa.dma_copy(dst=fs, src=flat.reshape((NSLOT, ROWS)), **_DMA)
    nisa.dma_copy(dst=seq[0:NSLOT, 3:3 + ROWS], src=fs, **_DMA)
    win = nl.ndarray((P, 4), dtype=nl.int32, buffer=nl.private_hbm, name=_uname("rw_win"))
    for k in range(4):
        st = _sb((NSLOT, ROWS), nl.int32)
        nisa.dma_copy(dst=st, src=seq[0:NSLOT, 3 - k:3 - k + ROWS], **_DMA)
        nisa.dma_copy(dst=win.ap(pattern=[[4 * ROWS, NSLOT], [4, ROWS]], offset=k), src=st, **_DMA)
    return win


def embed_own_rows(ids, embed_shard, vocab_base, world_group):
    """ids [128, 1] fp32 SBUF, embed_shard [V_S, H] bf16 (this rank's vocab rows vocab_base ..), vocab_base [1, 1]
    int32 -> [2, H] bf16 shared HBM: the embeddings of this rank's rows 2 r, 2 r + 1 (world reduce-scatter)."""
    vb = _sb((P, 1), nl.int32)
    nisa.dma_copy(dst=vb, src=vocab_base.ap(pattern=[[0, P], [1, 1]], offset=0), **_DMA)
    vbf = _sb((P, 1))
    nisa.tensor_copy(dst=vbf, src=vb)
    loc = _sb((P, 1))
    nisa.tensor_tensor(dst=loc, data1=ids, data2=vbf, op=nl.subtract)
    a = _sb((P, 1))
    nisa.tensor_scalar(dst=a, data=loc, op0=nl.greater_equal, operand0=0.0)
    b = _sb((P, 1))
    nisa.tensor_scalar(dst=b, data=loc, op0=nl.less, operand0=float(V_S))
    m = _sb((P, 1))
    nisa.tensor_tensor(dst=m, data1=a, data2=b, op=nl.multiply)
    nisa.tensor_tensor(dst=loc, data1=loc, data2=m, op=nl.multiply)
    lu = _sb((P, 1), nl.uint32)
    nisa.tensor_copy(dst=lu, src=loc, **_VEC)
    e = _sb((P, H), nl.bfloat16)
    nisa.dma_copy(dst=e, src=embed_shard.ap(pattern=[[H, P], [1, H]], offset=0, vector_offset=lu[0:P, 0:1],
                                            indirect_dim=0))
    # both programs gather and reduce ALL columns (identical data: a 64-rank collective may hand a program the other
    # program's lane), SBUF source / destination as engram_kernel
    nisa.tensor_scalar(dst=e, data=e, op0=nl.multiply, operand0=m)  # per-partition fp32 scalar (0 / 1)
    red = _sb((2, H), nl.bfloat16)
    ncc.reduce_scatter(srcs=[e], dsts=[red], op=nl.add, replica_group=world_group, collective_dim=0)
    x_own = nl.ndarray((2, H), dtype=nl.bfloat16, buffer=nl.private_hbm, name=_uname("x_own"))
    nisa.dma_copy(dst=x_own, src=red, **_DMA)
    return x_own

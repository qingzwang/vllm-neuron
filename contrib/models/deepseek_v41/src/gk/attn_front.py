# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 decode attention, part A ("front"): norm -> projections -> KV / compressed-KV / index-K writes.

Per chip one slot (sequence), 4 ranks x 2 LNC programs = 8 lanes, lane l = 2 * (rank in chip) + program. Each rank
owns T_SHARD = 2 of the slot's ROWS = 8 verify rows (row = 2 * rank + t). Every rank keeps a full replica of its
slot's caches (kernel tensors are per rank), so after one row gather every rank holds everything it needs.

Steps (inference/model.py Attention.forward / Compressor / Indexer, decode, one token per row):
 1. attn_norm of the rank's 2 rows; all-gather -> X [8, H] (raw, for the bf16 projections) and act-quantized Xq
    (FP8 block 32, ue8m0: the input of every FP8 Linear).
 2. Down projections, lane-split by output columns (w1 on Xq: wq_a 1280/8 | wkv 512/8; w2 on X: compressor
    wkv 512/8 (| wgate 512/8 at ratio 2) | indexer weights_proj 32/8), then one sendrecv + one lane-local
    all-gather over the chip assemble every column on every lane.
 3. qr = q_norm(qr); kv = fakequant_fp8(rope(kv_norm(kv))) -> the window rows.
 4. KV-source layers: ratio 1 latent = norm(ckv); ratio 2 latent = norm(softmax-pooled (prev, cur) pair), prev =
    the row before (row 0: the carried state). Index-K owners: k = fakequant_fp4_ue8m0(rope(k_norm(wk latent)));
    compressed row = fakequant_fp4_e4m3(rope(latent)). Rope of a compressed row is at its group's first position.
 5. Program 0 scatters the window rows (ring slot, host-computed), compressed rows and index-K rows (compressed
    index, out-of-range sentinel for rows that complete no group) into the caches; core barrier.

Layouts: weights are host-prepared per rank: w1/w2 [2 programs, 128, H/128, N] bf16 (k = c * 128 + p),
idx_wk_t [512, 128] bf16 (= wk^T). Rope tables are per row, host-computed (YaRN etc.), [8, 32] fp32.
"""


import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup
import nki.collectives as ncc

from . import fq
from .nk import unique_name

P_MAX = 128
H = 5120
KC = H // P_MAX  # 40 contraction chunks
ROWS = 8
T_SHARD = 2
LANES = 8
QL = 1280  # q_lora_rank
HD = 512  # head_dim (= kv width)
RD = 64  # rope dim
IDX_H = 32
IDX_D = 128
OOB = 1 << 30
_DMA = {"dge_mode": nisa.dge_mode.none}
_PIPE_FRONT = 21


def _sb(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def front_widths(ratio: int, kv_source: bool, index_source: bool):
    """(N1, N2, column offsets) of one lane's projection slice."""
    n1 = QL // LANES + HD // LANES  # 160 + 64
    n2 = 0
    if kv_source:
        n2 += HD // LANES * (2 if ratio == 2 else 1)
    if index_source:
        n2 += IDX_H // LANES
    return n1, n2


def _transpose_rows(rows_sb: nl.NkiTensor, dtype=nl.bfloat16):
    """rows [8, H] SBUF -> feature-major [128, KC, 8] SBUF (chunk c holds features c*128 .. c*128+127)."""
    R = rows_sb.shape[0]
    ps = nl.ndarray((P_MAX, KC, R), dtype=dtype, buffer=nl.psum)
    for c in range(KC):
        nisa.nc_transpose(dst=ps[0:P_MAX, c, 0:R], data=rows_sb[0:R, c * P_MAX:(c + 1) * P_MAX])
    t = _sb((P_MAX, KC, R), dtype)
    nisa.tensor_copy(dst=t, src=ps)
    return t


def _scale_rows(s_hbm: nl.NkiTensor, n: int):
    """A scale row [n] fp32 HBM -> [8, n] SBUF."""
    t = _sb((ROWS, n))
    nisa.dma_copy(dst=t, src=s_hbm.ap(pattern=[[0, ROWS], [1, n]]), **_DMA)
    return t


def _proj(xt: nl.NkiTensor, w_hbm: nl.NkiTensor, n: int, scale=None):
    """X @ W of one lane, [8, n] fp32 SBUF: xt [128, KC, 8], w_hbm [128, KC, n] bf16, or e4m3 with the columns' scales."""
    w = _sb((P_MAX, KC, n), nl.float8_e4m3 if scale is not None else nl.bfloat16)
    nisa.dma_copy(dst=w, src=w_hbm, **_DMA)
    ps = nl.ndarray((ROWS, n), dtype=nl.float32, buffer=nl.psum)
    for c in range(KC):
        nisa.nc_matmul(dst=ps, stationary=xt[0:P_MAX, c, 0:ROWS], moving=w[0:P_MAX, c, 0:n], accumulate=(c > 0))
    o = _sb((ROWS, n))
    if scale is not None:
        nisa.tensor_tensor(dst=o, data1=ps, data2=_scale_rows(scale, n), op=nl.multiply)
    else:
        nisa.tensor_copy(dst=o, src=ps)
    return o


def _scatter_rows(cache: nl.NkiTensor, rows_sb: nl.NkiTensor, slots_hbm: nl.NkiTensor):
    """cache [N, D] (HBM, same dtype as rows_sb [8, D]) row slots[t] <- rows_sb[t]; slot >= N skipped."""
    N, D = cache.shape
    sl = _sb((ROWS, 1), nl.int32)
    nisa.dma_copy(dst=sl, src=slots_hbm, **_DMA)
    slu = _sb((ROWS, 1), nl.uint32)
    nisa.tensor_copy(dst=slu, src=sl)
    return nisa.dma_copy(
        dst=cache.ap(pattern=[[D, ROWS], [1, D]], offset=0, vector_offset=slu[0:ROWS, 0:1], indirect_dim=0),
        src=rows_sb[0:ROWS, 0:D],
        oob_mode=nisa.oob_mode.skip,
    )


def _gather_rows(x_rows, chip_group, hook):
    """The slot's 8 normed rows on every rank (target)."""
    g = nl.ndarray((ROWS, H), dtype=x_rows.dtype, buffer=nl.shared_hbm, name=unique_name("attn_front_x"))
    ncc.all_gather(srcs=[x_rows], dsts=[g], replica_group=chip_group, collective_dim=0)
    hook()
    nisa.core_barrier(data=g, cores=(0, 1))
    X = _sb((ROWS, H), nl.bfloat16)
    nisa.dma_copy(dst=X, src=g, **_DMA)
    return X


def _gather_rows_aq(x_rows, norm_w, eps, chip_group):
    """The slot's 8 rows after attn_norm (none without ``norm_w``) and the FP8 activation fake-quant (drafter)."""
    xo = _sb((T_SHARD, H), nl.bfloat16)
    nisa.dma_copy(dst=xo, src=x_rows, **_DMA)
    both = _sb((T_SHARD, 2, H), nl.bfloat16)
    if norm_w is None:
        nisa.tensor_copy(dst=both[0:T_SHARD, 0, 0:H], src=xo)
        xsrc = (xo, H, 0)
    else:
        fq.rmsnorm_rows(xo, fq.load_row_bcast(norm_w, T_SHARD, H), eps, out=both[0:T_SHARD, 0, 0:H])
        xsrc = (both, 2 * H, 0)
    # on 80 partitions (through HBM) and straight into the gather's source
    fq.fq_fp8_block_wide(both[0:T_SHARD, 0, 0:H], 80, 32, src=xsrc, dst=(both, 2 * H, H, both[0:T_SHARD, 1, 0:H]))
    allr = _sb((ROWS, 2, H), nl.bfloat16)
    ncc.all_gather(srcs=[both.reshape((T_SHARD, 2 * H))], dsts=[allr.reshape((ROWS, 2 * H))],
                   replica_group=chip_group, collective_dim=0)
    return allr[0:ROWS, 1, 0:H]


def attn_front(
    x_rows: nl.NkiTensor,  # [2, H] bf16: this rank's rows; the target's are normed, in shared HBM and barriered
    norm_w: nl.NkiTensor,  # drafter: [H] fp32 attn_norm (None: the rows are normed)
    w1: nl.NkiTensor,  # [2, 128, KC, N1] bf16, or e4m3 with w1_s
    w2: nl.NkiTensor,  # [2, 128, KC, N2] bf16 or None
    q_norm_w: nl.NkiTensor,  # [1280] fp32
    kv_norm_w: nl.NkiTensor,  # [512] fp32
    cos_q: nl.NkiTensor, sin_q: nl.NkiTensor,  # [8, 32] fp32: row positions, this layer's rope
    win_slot: nl.NkiTensor,  # [8, 1] int32 ring slot per row (OOB: padding row)
    win_cache: nl.NkiTensor,  # [W, 512] bf16
    chip_group: ReplicaGroup,
    ratio: int,
    kv_source: bool,
    index_source: bool,
    eps: float,
    act_quant: bool,  # drafter: FP8 fake-quant of the projections' input, as the reference; the target skips it
    w1_s: nl.NkiTensor = None,  # [2, N1] fp32 scales of w1's columns
    comp_norm_w: nl.NkiTensor = None,  # [512] fp32
    idx_wk_t: nl.NkiTensor = None,  # [512, 128] bf16
    idx_k_norm_w: nl.NkiTensor = None,  # [128] fp32
    cos_g: nl.NkiTensor = None, sin_g: nl.NkiTensor = None,  # [8, 32] fp32: group-start positions, compress rope
    comp_slot: nl.NkiTensor = None,  # [8, 1] int32 compressed index per row (OOB: no group completes)
    carry_in: nl.NkiTensor = None,  # [1, 1024] fp32: ratio 2 pending (kv | gate) of the row before row 0
    comp_cache: nl.NkiTensor = None,  # [Nc, 512] bf16
    idxk_cache: nl.NkiTensor = None,  # [Nc, 128] bf16
    ag_hooks=(None, None),  # emit independent work into the waits of the two all-gathers (row, lane)
):
    """Returns dict of SBUF tiles: qr [8,1280] bf16, widx [8,32] bf16 (index sources), kv [8,512] bf16 (window rows),
    latent [8,512] bf16 (kv sources), state [8,1024] fp32 (ratio 2: each row's (kv|gate), the next carry)."""
    prg = nl.program_id(0)
    owns_k = kv_source and index_source
    n1, n2 = front_widths(ratio, kv_source, index_source)

    # 1. the slot's 8 normed rows on every rank
    if act_quant:
        X = _gather_rows_aq(x_rows, norm_w, eps, chip_group)
    else:
        X = _gather_rows(x_rows, chip_group, ag_hooks[0])

    # 2. lane-split down projections
    xt = _transpose_rows(X)
    p1 = _proj(xt, w1[prg], n1, w1_s[prg] if w1_s is not None else None)
    W = n1 + n2
    lane = _sb((ROWS, W))
    nisa.tensor_copy(dst=lane[0:ROWS, 0:n1], src=p1)
    if n2:
        p2 = _proj(xt, w2[prg], n2)
        nisa.tensor_copy(dst=lane[0:ROWS, n1:W], src=p2)
    pair = _sb((ROWS, 2, W))
    nisa.tensor_copy(dst=pair[0:ROWS, prg, 0:W], src=lane)
    nisa.sendrecv(src=lane, dst=pair[0:ROWS, 1 - prg, 0:W], send_to_rank=1 - prg, recv_from_rank=1 - prg,
                  pipe_id=_PIPE_FRONT)
    full = _sb((ROWS, 4, 2, W))
    ncc.all_gather(srcs=[pair.reshape((ROWS, 2 * W))], dsts=[full.reshape((ROWS, 8 * W))],
                   replica_group=chip_group, collective_dim=1)
    if ag_hooks[1] is not None:
        ag_hooks[1]()
    lanes = full.reshape((ROWS, LANES, W))

    def assemble(c0, width, dtype):
        out = _sb((ROWS, LANES, width), dtype)
        nisa.tensor_copy(dst=out, src=lanes[0:ROWS, 0:LANES, c0:c0 + width])
        return out.reshape((ROWS, LANES * width))

    qw, kw = QL // LANES, HD // LANES
    res = {}
    # 3. q / window kv
    qr_raw = assemble(0, qw, nl.bfloat16)  # wq_a output is bf16 in the reference
    res["qr"] = fq.rmsnorm_rows(qr_raw, fq.load_row_bcast(q_norm_w, ROWS, QL), eps)
    kv_raw = assemble(qw, kw, nl.bfloat16)
    kvn = fq.rmsnorm_rows(kv_raw, fq.load_row_bcast(kv_norm_w, ROWS, HD), eps)
    cq = _sb((ROWS, RD // 2)); nisa.dma_copy(dst=cq, src=cos_q, **_DMA)
    sq = _sb((ROWS, RD // 2)); nisa.dma_copy(dst=sq, src=sin_q, **_DMA)
    fq.rope_tail(kvn, cq, sq, RD)
    res["kv"] = fq.fq_fp8_block(kvn, 32)
    res["cos_q"], res["sin_q"] = cq, sq
    col = n1
    if kv_source:
        if ratio == 1:
            ckv = assemble(col, kw, nl.bfloat16)  # bf16 Linear
            col += kw
            pooled = ckv
        else:
            ckv = assemble(col, kw, nl.float32)
            cg = assemble(col + kw, kw, nl.float32)
            col += 2 * kw
            state = _sb((ROWS, 2 * HD))
            nisa.tensor_copy(dst=state[0:ROWS, 0:HD], src=ckv)
            nisa.tensor_copy(dst=state[0:ROWS, HD:2 * HD], src=cg)
            res["state"] = state
            prev = _sb((ROWS, 2 * HD))
            nisa.dma_copy(dst=prev[0:1, 0:2 * HD], src=carry_in, **_DMA)
            nisa.dma_copy(dst=prev[1:ROWS, 0:2 * HD], src=state[0:ROWS - 1, 0:2 * HD])
            # softmax over the pair (prev, cur) per feature, then the weighted sum
            m = _sb((ROWS, HD))
            nisa.tensor_tensor(dst=m, data1=prev[0:ROWS, HD:2 * HD], data2=cg, op=nl.maximum)
            ep = _sb((ROWS, HD))
            ec = _sb((ROWS, HD))
            nisa.tensor_tensor(dst=ep, data1=prev[0:ROWS, HD:2 * HD], data2=m, op=nl.subtract)
            nisa.activation(dst=ep, op=nl.exp, data=ep)
            nisa.tensor_tensor(dst=ec, data1=cg, data2=m, op=nl.subtract)
            nisa.activation(dst=ec, op=nl.exp, data=ec)
            den = _sb((ROWS, HD))
            nisa.tensor_tensor(dst=den, data1=ep, data2=ec, op=nl.add)
            nisa.reciprocal(dst=den, data=den)
            num = _sb((ROWS, HD))
            nisa.tensor_tensor(dst=ep, data1=ep, data2=prev[0:ROWS, 0:HD], op=nl.multiply)
            nisa.tensor_tensor(dst=ec, data1=ec, data2=ckv, op=nl.multiply)
            nisa.tensor_tensor(dst=num, data1=ep, data2=ec, op=nl.add)
            pooled = _sb((ROWS, HD), nl.bfloat16)  # kv.to(dtype) before the norm
            nisa.tensor_tensor(dst=pooled, data1=num, data2=den, op=nl.multiply)
        latent = fq.rmsnorm_rows(pooled, fq.load_row_bcast(comp_norm_w, ROWS, HD), eps)
        res["latent"] = latent
        cg_ = _sb((ROWS, RD // 2)); nisa.dma_copy(dst=cg_, src=cos_g, **_DMA)
        sg_ = _sb((ROWS, RD // 2)); nisa.dma_copy(dst=sg_, src=sin_g, **_DMA)
        if owns_k:
            # index key: k_norm(wk latent) -> rope -> fp4 (ue8m0, 32)
            lt = _sb((P_MAX, HD // P_MAX, ROWS), nl.bfloat16)
            pst = nl.ndarray((P_MAX, HD // P_MAX, ROWS), dtype=nl.bfloat16, buffer=nl.psum)
            for c in range(HD // P_MAX):
                nisa.nc_transpose(dst=pst[0:P_MAX, c, 0:ROWS], data=latent[0:ROWS, c * P_MAX:(c + 1) * P_MAX])
            nisa.tensor_copy(dst=lt, src=pst)
            wk = _sb((P_MAX, HD // P_MAX, IDX_D), nl.bfloat16)
            nisa.dma_copy(dst=wk, src=idx_wk_t.reshape((HD // P_MAX, P_MAX, IDX_D)).ap(
                pattern=[[IDX_D, P_MAX], [P_MAX * IDX_D, HD // P_MAX], [1, IDX_D]], offset=0), **_DMA)
            psk = nl.ndarray((ROWS, IDX_D), dtype=nl.float32, buffer=nl.psum)
            for c in range(HD // P_MAX):
                nisa.nc_matmul(dst=psk, stationary=lt[0:P_MAX, c, 0:ROWS], moving=wk[0:P_MAX, c, 0:IDX_D],
                               accumulate=(c > 0))
            kraw = _sb((ROWS, IDX_D), nl.bfloat16)
            nisa.tensor_copy(dst=kraw, src=psk)
            kn = fq.rmsnorm_rows(kraw, fq.load_row_bcast(idx_k_norm_w, ROWS, IDX_D), eps)
            fq.rope_tail(kn, cg_, sg_, RD)
            res["idxk"] = fq.fq_fp4_block(kn, 32, False)
        lr = _sb((ROWS, HD), nl.bfloat16)
        nisa.tensor_copy(dst=lr, src=latent)
        fq.rope_tail(lr, cg_, sg_, RD)
        res["comp"] = fq.fq_fp4_block(lr, 16, True)
    if index_source:
        ww = IDX_H // LANES
        wraw = assemble(col, ww, nl.bfloat16)
        res["widx"] = wraw
        col += ww

    # 5. cache writes (program 0), then order them before any read
    if prg == 0:
        _scatter_rows(win_cache, res["kv"], win_slot)
        if kv_source:
            _scatter_rows(comp_cache, res["comp"], comp_slot)
        if owns_k:
            _scatter_rows(idxk_cache, res["idxk"], comp_slot)
    nisa.core_barrier(data=win_cache, cores=(0, 1))
    if kv_source:
        nisa.core_barrier(data=comp_cache, cores=(0, 1))
    if owns_k:
        nisa.core_barrier(data=idxk_cache, cores=(0, 1))
    return res

# SPDX-License-Identifier: Apache-2.0
"""The decoder tail's key selection (pf/kernels/tail_index.py) for one context size, with the number of scanned key segments as
an input.

``live`` [1, 2] int32: segments that each program scans, the same count for both. Program p scans p, p + 2, ... Results of
segments that were not scanned are stale and masked before the merges; the block scores start at -inf. The result is that of a
scan of all keys."""

import nki
import nki.isa as nisa
import nki.language as nl
import torch

from deepseek_v41_neuron.pf.kernels.lnc import sync_inputs
from deepseek_v41_neuron.pf.kernels.tail_index import (BIG, BS, HEAD_DIM, KEY_TILE_SIZE, NUM_HEADS, P_MAX, TOPB, TOPK, _sb, _snake_topk, geometry)

F32, I32, BF16, U32 = nl.float32, nl.int32, nl.bfloat16, nl.uint32
LNC = 2
FP32_MIN = -3.4028234663852886e38
GROUP, MATMUL = 1024, 512


@nki.jit
def tail_l20_rt_kernel(q, keys, w, bound, live, ngroups: int, tag: str):
    return _tail_scan_rt(q, keys, w, bound, live, ngroups, tag, True)


@nki.jit
def key_scan_kernel(q, keys, w, bound, live, ngroups: int, winners: int, tag: str):
    """The best ``winners`` keys of each key segment, without the blocks."""
    return _tail_scan_rt(q, keys, w, bound, live, ngroups, tag, False, winners=winners)


def _load_keys_tile8(keys, key_transposed, seg_reg, row0, tag):
    """As tail_index._load_keys_tile for fp8 keys (the IDX1 codes, scale 2^-5 folded into w by the caller): the
    rows are DMAed as fp8, widened to bf16 in SBUF (exact: |code| <= 240), then transposed as before."""
    from deepseek_v41_neuron.pf.kernels.tail_index import KCH, KDMA
    per = KDMA // KCH
    for d in range(KEY_TILE_SIZE // KDMA):
        g8 = nl.ndarray((KCH, per, HEAD_DIM), dtype=keys.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=g8, src=keys.ap(pattern=[[HEAD_DIM, KCH], [KCH * HEAD_DIM, per], [1, HEAD_DIM]],
                                          offset=(row0 + d * KDMA) * HEAD_DIM, scalar_offset=seg_reg,
                                          indirect_dim=0),
                      dge_mode=nisa.dge_mode.hwdge, name=f"{tag}_k8{d}")
        grp = nl.ndarray((KCH, per, HEAD_DIM), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=grp, src=g8)
        for j in range(per):
            col = (d * per + j) * KCH
            ps = nl.ndarray((HEAD_DIM, KCH), dtype=BF16, buffer=nl.psum)
            nisa.nc_transpose(dst=ps, data=grp[0:KCH, j, 0:HEAD_DIM])
            nisa.tensor_copy(dst=key_transposed[0:HEAD_DIM, col:col + KCH], src=ps, engine=nisa.scalar_engine)

def _load_heads(q, rows, passes, H, tag):
    q_t = _sb((HEAD_DIM, passes, P_MAX), BF16)
    for i in range(passes):
        rows_q = _sb((P_MAX, HEAD_DIM), BF16)
        nisa.dma_copy(dst=rows_q, src=q.ap(pattern=[[NUM_HEADS * HEAD_DIM, rows], [passes * HEAD_DIM, H], [1, HEAD_DIM]],
                                           offset=i * HEAD_DIM), dge_mode=nisa.dge_mode.hwdge, name=f"{tag}_q{i}")
        ps = nl.ndarray((HEAD_DIM, P_MAX), dtype=BF16, buffer=nl.psum)
        nisa.nc_transpose(dst=ps, data=rows_q)
        nisa.tensor_copy(dst=q_t[0:HEAD_DIM, i, 0:P_MAX], src=ps)
    return q_t


def _load_queries(q, w, rows, tag):
    """The heads of ``rows`` queries side by side, so that a matmul fills the array's 128 columns: column c of pass i is head
    c % H passes + i of query c // H, H = 128 / rows. -> queries [HEAD_DIM, passes, 128] bf16, the columns' |weight| [128, passes],
    signs [128, passes, rows]: a column's sign at its query, 0 elsewhere. Of 128 queries: the weights themselves, no signs."""
    H = P_MAX // rows
    passes = NUM_HEADS // H
    if rows * H != P_MAX or passes * H != NUM_HEADS:
        raise ValueError(f"{rows} query rows")
    size = _sb((P_MAX, passes))
    nisa.dma_copy(dst=size, src=w.ap(pattern=[[NUM_HEADS, rows], [passes, H], [1, passes]], offset=0),
                  dge_mode=nisa.dge_mode.hwdge, name=f"{tag}_w")
    q_t = _load_heads(q, rows, passes, H, tag)
    if H == 1:
        return q_t, size, None
    sign = _sb((P_MAX, passes, rows), BF16)
    column = _sb((P_MAX, rows), I32)  # c // H == the query
    nisa.iota(dst=column, pattern=[[0, rows]], offset=0, channel_multiplier=1)
    query = _sb((P_MAX, rows))
    nisa.iota(dst=query, pattern=[[1, rows]], offset=0, channel_multiplier=0)
    nisa.tensor_scalar(dst=column, data=column, op0=nl.right_shift, operand0=H.bit_length() - 1)
    own = _sb((P_MAX, rows))
    nisa.tensor_copy(dst=own, src=column)
    nisa.tensor_tensor(dst=own, data1=own, data2=query, op=nl.equal)
    for i in range(passes):
        s_ = _sb((P_MAX, 1))
        nisa.tensor_scalar(dst=s_, data=size[0:P_MAX, i:i + 1], op0=nl.greater_equal, operand0=0.0, op1=nl.multiply, operand1=2.0)
        nisa.tensor_scalar(dst=s_, data=s_, op0=nl.add, operand0=-1.0)
        nisa.tensor_scalar(dst=sign[0:P_MAX, i, 0:rows], data=own, op0=nl.multiply, operand0=s_)
    nisa.activation(dst=size, op=nl.abs, data=size)
    return q_t, size, sign


def _score_heads(key_t, q_t, weight, scores):
    """_score_rows of 128 queries: a pass is a head, added on the vector engine. Consecutive additions go to different halves."""
    half = KEY_TILE_SIZE // 2
    relus = [_sb((P_MAX, half)) for _ in range(3)]
    for h in range(NUM_HEADS):
        for i, g in enumerate((0, half)):
            part, relu, total = nl.ndarray((P_MAX, half), dtype=F32, buffer=nl.psum), relus[(2 * h + i) % 3], scores[0:P_MAX, g:g + half]
            for m in range(0, half, MATMUL):
                nisa.nc_matmul(dst=part[0:P_MAX, m:m + MATMUL], stationary=q_t[0:HEAD_DIM, h, 0:P_MAX],
                               moving=key_t[0:HEAD_DIM, g + m:g + m + MATMUL])
            nisa.activation(dst=relu, op=nl.relu, data=part, scale=HEAD_DIM**-0.5)
            if h:
                nisa.scalar_tensor_tensor(dst=total, data=relu, op0=nl.multiply, operand0=weight[0:P_MAX, h:h + 1], op1=nl.add,
                                          operand1=total)
            else:
                nisa.tensor_scalar(dst=total, data=relu, op0=nl.multiply, operand0=weight[0:P_MAX, 0:1], engine=nisa.vector_engine)


def _score_rows(key_t, q_t, size, sign, scores, rows):
    """scores [rows, 4096] fp32 = sum over heads of weight relu(query . key) / sqrt(HEAD_DIM): the products of 128 columns in one
    matmul, their sum over a query's columns in another. 128 queries leave one head a column: nothing to sum."""
    if rows == P_MAX:
        return _score_heads(key_t, q_t, size, scores)
    for g in range(0, KEY_TILE_SIZE, GROUP):
        total = nl.ndarray((rows, GROUP), dtype=F32, buffer=nl.psum)
        for i in range(q_t.shape[1]):
            part, relu = nl.ndarray((P_MAX, GROUP), dtype=F32, buffer=nl.psum), _sb((P_MAX, GROUP), BF16)
            for m in range(0, GROUP, MATMUL):
                nisa.nc_matmul(dst=part[0:P_MAX, m:m + MATMUL], stationary=q_t[0:HEAD_DIM, i, 0:P_MAX],
                               moving=key_t[0:HEAD_DIM, g + m:g + m + MATMUL])
            nisa.activation(dst=relu, op=nl.relu, data=part, scale=size[0:P_MAX, i:i + 1])
            for m in range(0, GROUP, MATMUL):
                nisa.nc_matmul(dst=total[0:rows, m:m + MATMUL], stationary=sign[0:P_MAX, i, 0:rows],
                               moving=relu[0:P_MAX, m:m + MATMUL])
        nisa.tensor_scalar(dst=scores[0:rows, g:g + GROUP], data=total, op0=nl.multiply, operand0=HEAD_DIM**-0.5,
                           engine=nisa.vector_engine)


def _store_winners(vals, idx, m, out_v, out_i, col, grp, tag, scalar_offset=None):
    """A top-k's tile (partition 16 g + c: row 8 grp + g, every 16th winner from c) -> rows 128 grp + ... of the outputs, at col."""
    ii = _sb((P_MAX, m), I32)
    nisa.tensor_copy(dst=ii, src=idx[0:P_MAX, 0:m], engine=nisa.vector_engine)
    kw = dict(scalar_offset=scalar_offset, indirect_dim=1) if scalar_offset is not None else {}
    W = out_v.shape[1]
    for dst, src, nm in ((out_v, vals[0:P_MAX, 0:m], "v"), (out_i, ii, "i")):
        nisa.dma_copy(dst=dst.ap(pattern=[[W, P_MAX], [1, m]], offset=grp * P_MAX * W + col, **kw), src=src,
                      dge_mode=nisa.dge_mode.hwdge, name=f"{tag}_{nm}")


def _tail_scan_rt(q, keys, w, bound, live, ngroups, tag, blocks, cmask=None, winners=TOPK):
    Kp = keys.shape[0]
    sync_inputs(q, keys, w, bound, live, cmask)
    SEG, NS, SB, n0, BSEG, NBS = geometry(Kp)
    TPS = SEG // KEY_TILE_SIZE
    pid = nl.program_id(0)
    n0 if pid == 0 else NS // 2
    kv = nl.ndarray((ngroups * P_MAX, NS * winners // 16), dtype=BF16, buffer=nl.shared_hbm, name=f"{tag}_kv")
    ki = nl.ndarray((ngroups * P_MAX, NS * winners // 16), dtype=I32, buffer=nl.shared_hbm, name=f"{tag}_ki")
    if blocks:
        bv = nl.ndarray((ngroups * P_MAX, 2 * NBS * TOPB // 16), dtype=BF16, buffer=nl.shared_hbm, name=f"{tag}_bv")
        bi = nl.ndarray((ngroups * P_MAX, 2 * NBS * TOPB // 16), dtype=I32, buffer=nl.shared_hbm, name=f"{tag}_bi")
    WBP = NBS * BSEG  # this program's local blocks (block segment b: scratch rows [128 b, 128 b + 128))
    MSEG = BSEG // SB  # key segments a block segment
    assert NBS == 1 or MSEG & (MSEG - 1) == 0
    skey = nl.ndarray((P_MAX, SEG), dtype=BF16, buffer=nl.private_hbm, name=f"{tag}_skey")
    NB = Kp // BS
    if blocks:
        sblk = nl.ndarray((NBS * P_MAX, BSEG), dtype=BF16, buffer=nl.private_hbm, name=f"{tag}_sblk")

    # ---- query tile, weights, bounds of the real rows
    R = ngroups * 8
    q_t, size, sign = _load_queries(q, w, R, tag)
    bnd = _sb((R, 1))
    nisa.dma_copy(dst=bnd, src=bound[0:R, 0:1], name="tb")
    # floor(bound / 8) (bound >= -1: -1 -> -1): (bound + 8) / 8 truncated, - 1
    bi32 = _sb((R, 1), I32)
    nisa.tensor_scalar(dst=bnd, data=bnd, op0=nl.add, operand0=8.0)
    nisa.tensor_copy(dst=bi32, src=bnd)
    nisa.tensor_scalar(dst=bnd, data=bnd, op0=nl.add, operand0=-8.0)
    nisa.tensor_scalar(dst=bi32, data=bi32, op0=nl.right_shift, operand0=3)
    lastb = _sb((R, 1))
    nisa.tensor_copy(dst=lastb, src=bi32)
    nisa.tensor_scalar(dst=lastb, data=lastb, op0=nl.add, operand0=-1.0)
    zero1 = _sb((R, 1))
    nisa.memset(dst=zero1, value=0.0)
    biota = _sb((R, KEY_TILE_SIZE // BS))
    nisa.iota(dst=biota, pattern=[[1, KEY_TILE_SIZE // BS]], offset=0, channel_multiplier=0)

    # ---- block scratch := -inf (same instruction structure on both programs: LNC2 needs equal control flow)
    negt = _sb((R, SB), BF16)
    nisa.memset(dst=negt, value=FP32_MIN)
    if blocks:
        for c in range(0, WBP, SB):
            nisa.dma_copy(dst=sblk.ap(pattern=[[BSEG, R], [1, SB]], offset=(c // BSEG) * P_MAX * BSEG + c % BSEG),
                          src=negt, name=f"tneg{c}")

    # loop state: key row s SEG, key-winner column s 512, block scratch column i SB, s SEG as fp32
    segrow = _sb((1, 1), I32)
    nisa.memset(dst=segrow, value=pid * SEG)
    kcol = _sb((1, 1), I32)
    nisa.memset(dst=kcol, value=pid * winners // 16)
    bcol = _sb((1, 1), I32)  # element offset of local segment i's blocks in the scratch
    nisa.memset(dst=bcol, value=0)
    iseg = _sb((1, 1), I32)
    nisa.memset(dst=iseg, value=0)
    btmp = _sb((1, 1), I32)
    segf = _sb((R, 1))
    nisa.memset(dst=segf, value=float(pid * SEG))
    nseg = _sb((1, 1), I32)
    # runtime trip count (live [1, 2] i32, both entries equal: live_counts): a static slice, the same on both
    # programs (no program-id-dependent addressing)
    nisa.dma_copy(dst=nseg, src=live[0:1, 0:1], name=f"{tag}_nseg")
    # the register is loaded from a COMPUTE-engine output (as the MoE / indexer kernels do), never straight from a
    # DMA destination: register_load is not ordered after the DMA write, so it could read the tile's stale value
    # (the previous call's count) on one core -> unequal trip counts on the two programs -> barrier deadlock
    nsegc = _sb((1, 1), I32)
    nisa.tensor_scalar(dst=nsegc, data=nseg, op0=nl.add, operand0=0)
    seg_reg, kcol_reg, bcol_reg, n_reg = (nisa.register_alloc() for _ in range(4))
    nisa.register_load(dst=n_reg, src=nsegc)
    key_t = _sb((HEAD_DIM, KEY_TILE_SIZE), BF16)
    scores = _sb((R, KEY_TILE_SIZE))
    store = _sb((R, KEY_TILE_SIZE), BF16)
    rel = _sb((R, 1))
    relb = _sb((R, 1))
    bmax = _sb((R, KEY_TILE_SIZE // BS))
    eq = _sb((R, KEY_TILE_SIZE // BS))
    bmb = _sb((R, KEY_TILE_SIZE // BS), BF16)
    mcol = _sb((1, 1), I32)  # candidate mask column of the segment: s SEG / 8
    nisa.memset(dst=mcol, value=pid * SB)
    mcol_reg = nisa.register_alloc()
    mt = _sb((R, KEY_TILE_SIZE // BS, 1), BF16)
    mtf = _sb((R, KEY_TILE_SIZE // BS, 1))

    def _segment(_):
        nisa.register_load(dst=seg_reg, src=segrow)
        nisa.register_load(dst=kcol_reg, src=kcol)
        nisa.register_load(dst=bcol_reg, src=bcol)
        nisa.register_load(dst=mcol_reg, src=mcol)
        for t in range(TPS):
            _load_keys_tile8(keys, key_t, seg_reg, t * KEY_TILE_SIZE, f"ts{t}")
            _score_rows(key_t, q_t, size, sign, scores, R)
            if cmask is not None:  # + the candidate mask (0 / -inf a block of 8 keys)
                nisa.dma_copy(dst=mt.reshape((R, KEY_TILE_SIZE // BS)),
                              src=cmask.ap(pattern=[[NB, R], [1, KEY_TILE_SIZE // BS]],
                                           offset=t * (KEY_TILE_SIZE // BS), scalar_offset=mcol_reg,
                                           indirect_dim=1), name=f"tcm_ld{t}")
                nisa.tensor_copy(dst=mtf, src=mt)
                s3 = scores.reshape((R, KEY_TILE_SIZE // BS, BS))
                nisa.tensor_tensor(dst=s3, data1=s3, data2=mtf.broadcast(2, BS), op=nl.add)
            # keys j of the tile are visible when j <= bound - (s SEG + t 4096)
            nisa.tensor_tensor(dst=rel, data1=bnd, data2=segf, op=nl.subtract)
            nisa.tensor_scalar(dst=rel, data=rel, op0=nl.add, operand0=-float(t * KEY_TILE_SIZE))
            nisa.range_select(dst=store, on_true_tile=scores, comp_op0=nl.greater_equal,
                              comp_op1=nl.less_equal, bound0=zero1, bound1=rel,
                              reduce_cmd=nisa.reduce_cmd.reset_reduce, reduce_res=None, reduce_op=nl.maximum,
                              range_start=0, on_false_value=FP32_MIN)
            nisa.dma_copy(dst=skey.ap(pattern=[[SEG, R], [1, KEY_TILE_SIZE]], offset=t * KEY_TILE_SIZE),
                          src=store, dge_mode=nisa.dge_mode.hwdge, name=f"tsk{t}")
            if not blocks:
                continue
            # block maxima; the block of the last visible key -> +BIG
            nisa.tensor_reduce(dst=bmax, op=nl.maximum, data=store.reshape((R, KEY_TILE_SIZE // BS, BS)),
                               axis=2)
            nisa.tensor_scalar(dst=relb, data=segf, op0=nl.multiply, operand0=1.0 / BS,
                               op1=nl.add, operand1=float(t * KEY_TILE_SIZE // BS))
            nisa.tensor_tensor(dst=relb, data1=lastb, data2=relb, op=nl.subtract)
            nisa.tensor_scalar(dst=eq, data=biota, op0=nl.equal, operand0=relb)
            nisa.tensor_scalar(dst=eq, data=eq, op0=nl.multiply, operand0=2.0, op1=nl.add, operand1=-1.0)
            nisa.tensor_scalar(dst=eq, data=eq, op0=nl.multiply, operand0=BIG)  # +-BIG
            nisa.tensor_tensor(dst=bmax, data1=bmax, data2=eq, op=nl.maximum)
            nisa.tensor_copy(dst=bmb, src=bmax)
            nisa.dma_copy(dst=sblk.ap(pattern=[[BSEG, R], [1, KEY_TILE_SIZE // BS]],
                                      offset=t * (KEY_TILE_SIZE // BS), scalar_offset=bcol_reg, indirect_dim=1),
                          src=bmb, dge_mode=nisa.dge_mode.hwdge, name=f"tsb{t}")
        for grp in range(ngroups):
            vals = _sb((P_MAX, winners), BF16)
            idx = _sb((P_MAX, winners), U32)
            _snake_topk(skey, SEG, 0, SEG, winners, grp, vals, idx, f"tk{grp}")
            _store_winners(vals, idx, winners // 16, kv, ki, 0, grp, f"tkw{grp}", kcol_reg)
        nisa.tensor_scalar(dst=segrow, data=segrow, op0=nl.add, operand0=2 * SEG)
        nisa.tensor_scalar(dst=kcol, data=kcol, op0=nl.add, operand0=winners // 8)
        nisa.tensor_scalar(dst=iseg, data=iseg, op0=nl.add, operand0=1)
        sh = MSEG.bit_length() - 1
        nisa.tensor_scalar(dst=bcol, data=iseg, op0=nl.right_shift, operand0=sh, op1=nl.left_shift,
                           operand1=(P_MAX * BSEG).bit_length() - 1)
        nisa.tensor_scalar(dst=btmp, data=iseg, op0=nl.bitwise_and, operand0=MSEG - 1, op1=nl.left_shift,
                           operand1=SB.bit_length() - 1)
        nisa.tensor_tensor(dst=bcol, data1=bcol, data2=btmp, op=nl.add)
        nisa.tensor_scalar(dst=segf, data=segf, op0=nl.add, operand0=float(2 * SEG))
        nisa.tensor_scalar(dst=mcol, data=mcol, op0=nl.add, operand0=2 * SB)

    nl.fori_loop(0, n_reg, _segment, step=1)

    if not blocks:
        # both programs wrote columns of every row: sync before either returns (on LNC2 the consumers' row halves
        # run on the two cores; without this, one core read the other program's columns before they were written)
        nisa.core_barrier(kv, (0, 1))
        nisa.core_barrier(ki, (0, 1))
        return kv, ki
    # ---- top-2048 blocks of each block segment of this program
    for b in range(NBS):
        for grp in range(ngroups):
            vals = _sb((P_MAX, TOPB), BF16)
            idx = _sb((P_MAX, TOPB), U32)
            _snake_topk(sblk, BSEG, b * P_MAX * BSEG, BSEG, TOPB, grp, vals, idx, f"tb{b}_{grp}")
            _store_winners(vals, idx, TOPB // 16, bv, bi, (pid * NBS + b) * TOPB // 16, grp, f"tbw{b}_{grp}")
    for t_ in (kv, ki, bv, bi):  # cross-program sync before returning (see above)
        nisa.core_barrier(t_, (0, 1))
    return kv, ki, bv, bi


def live(end, positions: int, winners: int = TOPK):
    """Of a context of ``positions`` keys, with ``end`` [1] live ones: (key segments that each of the two programs scans
    [1, 2], winner columns they fill [1, 1]). Both programs scan the same number, so the last may lie past ``end``:
    with different trip counts they lose step and the device hangs."""
    segment, segments = geometry(positions)[:2]
    used = torch.div(end + (segment - 1), segment, rounding_mode="trunc").clamp(min=1, max=segments)
    trips = torch.div(used + 1, 2, rounding_mode="trunc").to(torch.int32)
    return torch.stack([trips, trips], 1), (used * (winners // 16)).to(torch.int32).reshape(1, 1)


def _merge(kv, ki, ncol, ngroups, k, decode, tag):
    """The top k of each row's winners kv [128 ngroups, W] (row r on partitions 16 r ... 16 r + 15; columns >= ncol [1, 1] i32
    are stale and ignored) and what their entries of ki decode to -> [128, k] i32 key positions / block ids in unspecified
    order (-1: none). decode(ki, col, m) -> position from the segment-local index and the winner's column. Row groups of 8
    are split over the two programs; an odd last group is done by both."""
    W, m = kv.shape[1], k // 16
    assert W & (W - 1) == 0
    sync_inputs(kv, ki, ncol)
    pid = nl.program_id(0)
    out = nl.ndarray((P_MAX, k), dtype=I32, buffer=nl.shared_hbm, name=f"{tag}_sel")
    nc = _sb((P_MAX, 1), I32)
    nisa.dma_copy(dst=nc, src=ncol.ap(pattern=[[0, P_MAX], [1, 1]], offset=0), name="mg_nc")
    ncf = _sb((P_MAX, 1))
    nisa.tensor_copy(dst=ncf, src=nc)
    r0 = _sb((P_MAX, 1), I32)  # element of the row's first partition
    nisa.iota(dst=r0, pattern=[[1, 1]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=r0, data=r0, op0=nl.right_shift, operand0=4, op1=nl.left_shift, operand1=4 + W.bit_length() - 1)
    colf = _sb((P_MAX, W))
    nisa.iota(dst=colf, pattern=[[1, W]], offset=0, channel_multiplier=0)
    dead = _sb((P_MAX, W), nl.uint8)
    nisa.tensor_scalar(dst=dead, data=colf, op0=nl.greater_equal, operand0=ncf)
    for i in range(-(-ngroups // 2)):
        grp = min(2 * i + pid, ngroups - 1)
        sn = _sb((P_MAX, W), BF16)
        nisa.dma_copy(dst=sn, src=kv.ap(pattern=[[W, P_MAX], [1, W]], offset=grp * P_MAX * W), dge_mode=nisa.dge_mode.hwdge,
                      name=f"mg_v{i}")
        nisa.tensor_copy_predicated(dst=sn, src=-3.0e38, predicate=dead)
        vals, idx = _sb((P_MAX, k), BF16), _sb((P_MAX, k), U32)
        nisa.topk(val_dst=vals, idx_dst=idx, src=sn, n=16 * W)
        # winner e: partition e % 16 of its row, column e // 16; ki there (one element copy a winner)
        e, col, off = (_sb((P_MAX, m), I32) for _ in range(3))
        nisa.tensor_copy(dst=e, src=idx[0:P_MAX, 0:m], engine=nisa.vector_engine)
        nisa.tensor_scalar(dst=col, data=e, op0=nl.right_shift, operand0=4)
        nisa.tensor_scalar(dst=off, data=e, op0=nl.bitwise_and, operand0=15, op1=nl.left_shift, operand1=W.bit_length() - 1)
        nisa.tensor_tensor(dst=off, data1=off, data2=col, op=nl.add)
        nisa.tensor_tensor(dst=off, data1=off, data2=r0.broadcast(1, m), op=nl.add)
        loc = _sb((P_MAX, m), I32)
        for x in range(m):
            nisa.dma_copy(dst=loc[0:P_MAX, x:x + 1],
                          src=ki.reshape((ki.shape[0] * W, 1)).ap(pattern=[[1, P_MAX], [1, 1]], offset=grp * P_MAX * W,
                                    vector_offset=off[0:P_MAX, x:x + 1], indirect_dim=0), name=f"mg_i{i}_{x}")
        pos = decode(loc, col, m)
        none = _sb((P_MAX, m), nl.uint8)
        nisa.tensor_scalar(dst=none, data=vals[0:P_MAX, 0:m], op0=nl.less_equal, operand0=-1.0e38)
        nisa.tensor_copy_predicated(dst=pos, src=-1, predicate=none)
        nisa.dma_copy(dst=out.ap(pattern=[[k, 8], [m, 16], [1, m]], offset=grp * 8 * k), src=pos,
                      dge_mode=nisa.dge_mode.hwdge, name=f"mg_o{i}")
    nisa.core_barrier(out, (0, 1))
    return out


def _unsnake(loc, n, m):
    """The column (e % 16) n / 16 + e // 16 of snake index e = loc inside its n-wide segment."""
    a, b = _sb((P_MAX, m), I32), _sb((P_MAX, m), I32)
    nisa.tensor_scalar(dst=a, data=loc, op0=nl.bitwise_and, operand0=15, op1=nl.left_shift,
                       operand1=(n // 16).bit_length() - 1)
    nisa.tensor_scalar(dst=b, data=loc, op0=nl.right_shift, operand0=4)
    nisa.tensor_tensor(dst=a, data1=a, data2=b, op=nl.add)
    return a


@nki.jit
def tail_merge_keys_kernel(kv, ki, ncol, seg: int, ngroups: int, winners: int, tag: str):
    """The best ``winners`` keys over those of each segment s (columns [s winners / 16, (s + 1) winners / 16))."""

    def decode(loc, col, m):
        a, b = _unsnake(loc, seg, m), _sb((P_MAX, m), I32)
        nisa.tensor_scalar(dst=b, data=col, op0=nl.right_shift, operand0=(winners // 16).bit_length() - 1, op1=nl.left_shift,
                           operand1=seg.bit_length() - 1)
        nisa.tensor_tensor(dst=a, data1=a, data2=b, op=nl.add)
        return a

    return _merge(kv, ki, ncol, ngroups, winners, decode, tag)


@nki.jit
def tail_merge_blocks_kernel(bv, bi, ncol, bseg: int, nbs: int, sb: int, ngroups: int, tag: str):
    """The top-2048 blocks over the block-segment winners (columns [(p nbs + b) 128, + 128): program p, its block
    segment b, whose key segments of sb blocks are every other one from p)."""
    LT, LB, LS = (TOPB // 16).bit_length() - 1, bseg.bit_length() - 1, sb.bit_length() - 1
    assert nbs & (nbs - 1) == 0

    def decode(loc, col, m):
        lb, t = _unsnake(loc, bseg, m), _sb((P_MAX, m), I32)
        if nbs > 1:  # + b bseg
            nisa.tensor_scalar(dst=t, data=col, op0=nl.right_shift, operand0=LT, op1=nl.bitwise_and, operand1=nbs - 1)
            nisa.tensor_scalar(dst=t, data=t, op0=nl.left_shift, operand0=LB)
            nisa.tensor_tensor(dst=lb, data1=lb, data2=t, op=nl.add)
        # (p + 2 (lb // sb)) sb + lb % sb = lb + (lb // sb) sb + p sb
        nisa.tensor_scalar(dst=t, data=lb, op0=nl.right_shift, operand0=LS, op1=nl.left_shift, operand1=LS)
        nisa.tensor_tensor(dst=lb, data1=lb, data2=t, op=nl.add)
        nisa.tensor_scalar(dst=t, data=col, op0=nl.right_shift, operand0=LT + nbs.bit_length() - 1, op1=nl.left_shift,
                           operand1=LS)
        nisa.tensor_tensor(dst=lb, data1=lb, data2=t, op=nl.add)
        return lb

    return _merge(bv, bi, ncol, ngroups, TOPB, decode, tag)


@nki.jit
def cand_mask_kernel(cand, nb: int, rows: int):
    """cand [128, NC] i32 block ids (-1 none), ``rows`` real rows -> cmask [128 nb, 1] bf16 (row-major [128, nb]: 0 / -inf).
    A row's candidates are spread over several partitions: a DMA then scatters 128 of them, however few rows there are."""
    NC = cand.shape[1]
    SB = 512
    spread = 1
    while rows * spread * 2 <= P_MAX:
        spread *= 2
    W, n = NC // spread, rows * spread
    if nb & (nb - 1) or NC % spread:
        raise ValueError(f"{nb} blocks, {NC} candidates")
    pid = nl.program_id(0)
    sync_inputs(cand)
    cmask = nl.ndarray((P_MAX * nb, 1), dtype=BF16, buffer=nl.shared_hbm, name="cmask_once")
    negt = _sb((P_MAX, SB), BF16)
    nisa.memset(dst=negt, value=FP32_MIN)
    half = nb // 2
    for c in range(pid * half, (pid + 1) * half, SB):
        w_ = min(SB, (pid + 1) * half - c)
        nisa.dma_copy(dst=cmask.ap(pattern=[[nb, P_MAX], [1, w_]], offset=c), src=negt[0:P_MAX, 0:w_], name=f"cmo_f{c}")
    nisa.core_barrier(cmask, (0, 1))
    cid, neg = _sb((n, W), I32), _sb((n, W), I32)
    nisa.dma_copy(dst=cid, src=cand.ap(pattern=[[NC, rows], [W, spread], [1, W]], offset=0), dge_mode=nisa.dge_mode.hwdge,
                  name="cmo_cid")
    rbase = _sb((n, 1), I32)
    nisa.iota(dst=rbase, pattern=[[1, 1]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=rbase, data=rbase, op0=nl.right_shift, operand0=spread.bit_length() - 1, op1=nl.left_shift,
                       operand1=nb.bit_length() - 1)
    nisa.tensor_scalar(dst=neg, data=cid, op0=nl.less, operand0=0)
    nisa.tensor_scalar(dst=neg, data=neg, op0=nl.left_shift, operand0=30)
    nisa.tensor_tensor(dst=cid, data1=cid, data2=rbase.broadcast(1, W), op=nl.add)
    nisa.tensor_tensor(dst=cid, data1=cid, data2=neg, op=nl.add)
    zt = _sb((n, 1), BF16)
    nisa.memset(dst=zt, value=0.0)
    for j in range(pid, W, 2):
        nisa.dma_copy(dst=cmask.ap(pattern=[[1, n], [1, 1]], offset=0, vector_offset=cid[0:n, j:j + 1],
                                   indirect_dim=0), src=zt, oob_mode=nisa.oob_mode.skip, name=f"cmo_s{j}")
    nisa.core_barrier(cmask, (0, 1))
    return cmask


@nki.jit
def tail_cand_m_rt_kernel(q, keys, w, bound, live, cmask, ngroups: int, tag: str):
    """tail_cand_rt_kernel with the prebuilt candidate mask (CMASK_ONCE)."""
    return _tail_scan_rt(q, keys, w, bound, live, ngroups, tag, False, cmask)



# SPDX-License-Identifier: Apache-2.0
"""Selection of the compressed keys a decode row attends to (the index-source layers).

The 8 lanes of a slot's chip (4 ranks x 2 programs) all hold the whole key cache. For the slot's 8 rows, 32 heads:

    q   = fp4(rope(wq_b(act_quant(qr))))                  [8, 32, 128]
    w   = weights_proj(x) * 128^-0.5 * 32^-0.5            [8, 32]
    s   = sum_h w[t, h] * relu(q[t, h] . k[key])          keys past the row's length: -BIG
    top = top-512(s)                                      ties at the cut: the smaller position first

``select`` scores every key below the slot's length: the keys are split into interleaved tiles (tile j belongs to lane
j % 8), a runtime loop covers the tiles in use, every lane takes its top 512, and the chip merges them. Layer 20 also
takes the best 2,048 blocks of 8 keys (a block's best score; the block of the newest key always). ``select_candidates``
is for the layers after it, which rank only the keys of those blocks. Ranking is on bf16 scores (nisa.topk)."""

import nki.isa as nisa
import nki.language as nl
import nki.collectives as ncc
from nki.collectives import ReplicaGroup

from deepseek_v41_neuron.gk.nk import indexer_topk_merge

from . import fq
from . import idx_exact

P_MAX = 128
ROWS = 8
QL = 1280
IDX_H = 32
IDX_D = 128
RD = 64
TOPK = 512
CAND_BLOCKS = 2048
CAND_BS = 8
BIG = 1.0e30
CHUNK = 512
LANES = 8
_DMA = {"dge_mode": nisa.dge_mode.none}
_DYN = {}  # DMAs inside runtime loops / branches (a precomputed-descriptor DMA there fails to compile)
_HW = {"dge_mode": nisa.dge_mode.hwdge}  # runtime-offset reads of kernel inputs inside runtime loops
# shared-HBM names must be the same in both programs' traces: unique_name's counter is reset for each
from deepseek_v41_neuron.gk.nk import unique_name as _uname  # noqa: E402


_PIPE_CAND = 22
SNAKE_PARTITIONS = 16
TOPK_SEL_MAX = 32768  # keys of one nisa.topk
IDX_TILE = 2048  # keys of a lane tile, ratio-1 cache (ratio 2: half)
# Lane tiles of a loop iteration, times what gives a ratio-2 iteration the keys of a ratio-1 one. An iteration has about
# 9 us that are not scoring; up to an iteration of tiles past the length is scored and comes out as -BIG
_UNROLL = 2


def _sb(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def idx_query(qr: nl.NkiTensor, wq_b: nl.NkiTensor, cos_q: nl.NkiTensor, sin_q: nl.NkiTensor):
    """qr [8, 1280] bf16 SBUF, wq_b [128, 10, 4096] bf16 HBM (k = c*128 + p), cos/sin [8, 32] fp32 SBUF ->
    q_t [128 (dim), 2 (group), 128 (4 tokens x 32 heads)] bf16 SBUF: the score's stationary per token group."""
    KQ = QL // P_MAX
    xq = fq.fq_fp8_block(qr, 32)
    pst = nl.ndarray((P_MAX, KQ, ROWS), dtype=nl.bfloat16, buffer=nl.psum)
    for c in range(KQ):
        nisa.nc_transpose(dst=pst[0:P_MAX, c, 0:ROWS], data=xq[0:ROWS, c * P_MAX:(c + 1) * P_MAX])
    xt = _sb((P_MAX, KQ, ROWS), nl.bfloat16)
    nisa.tensor_copy(dst=xt, src=pst)
    w = _sb((P_MAX, KQ, IDX_H * IDX_D), nl.bfloat16)
    nisa.dma_copy(dst=w, src=wq_b, **_DMA)
    q = _sb((ROWS, IDX_H * IDX_D), nl.bfloat16)
    for n in range(IDX_H * IDX_D // 512):
        ps = nl.ndarray((ROWS, 512), dtype=nl.float32, buffer=nl.psum)
        for c in range(KQ):
            nisa.nc_matmul(dst=ps, stationary=xt[0:P_MAX, c, 0:ROWS], moving=w[0:P_MAX, c, n * 512:(n + 1) * 512],
                           accumulate=(c > 0))
        nisa.tensor_copy(dst=q[0:ROWS, n * 512:(n + 1) * 512], src=ps)
    q3 = q.reshape((ROWS, IDX_H, IDX_D))
    fq.rope_tail(q3, cos_q, sin_q, RD)
    qf = fq.fq_fp4_block_wide(q, P_MAX, 32, False)
    # feature-major: qt[d, h, t] then regroup to [d, g, (t - 4g) * 32 + h]
    pq = nl.ndarray((P_MAX, IDX_H, ROWS), dtype=nl.bfloat16, buffer=nl.psum)
    for h in range(IDX_H):
        nisa.nc_transpose(dst=pq[0:P_MAX, h, 0:ROWS], data=qf[0:ROWS, h * IDX_D:(h + 1) * IDX_D])
    q_t = _sb((P_MAX, 2, 4, IDX_H), nl.bfloat16)
    for g in range(2):
        for i in range(4):
            nisa.tensor_copy(dst=q_t[0:P_MAX, g, i, 0:IDX_H], src=pq[0:P_MAX, 0:IDX_H, 4 * g + i])
    return q_t.reshape((P_MAX, 2, 4 * IDX_H))


def head_weights(widx: nl.NkiTensor):
    """widx [8, 32] bf16 SBUF -> [128, 8] bf16 SBUF: [32 i + h, t] = w[t, h] / 64 for i in 0 .. 3."""
    ws = _sb((ROWS, IDX_H), nl.bfloat16)
    nisa.tensor_scalar(dst=ws, data=widx, op0=nl.multiply, operand0=1.0 / 64.0)
    pw = nl.ndarray((P_MAX, ROWS), dtype=nl.bfloat16, buffer=nl.psum)
    for i in range(4):
        nisa.nc_transpose(dst=pw[i * IDX_H:(i + 1) * IDX_H, 0:ROWS], data=ws[0:ROWS, 0:IDX_H])
    out = _sb((P_MAX, ROWS), nl.bfloat16)
    nisa.tensor_copy(dst=out, src=pw)
    return out


def _gather_lanes(vals: nl.NkiTensor, pos: nl.NkiTensor, slots: int, chip_group: ReplicaGroup, bound: int):
    """The candidates of all lanes on every lane: vals (bf16 or fp32) and pos (int32) [8, 16, cols] HBM ->
    [8, 16 * 8 * cols] each, private HBM, a row's candidates ordered (partition, slot, lane, column); and the count of
    positions outside [-1, bound) (_count_bad)."""
    prg = nl.program_id(0)
    cols = vals.shape[2]
    words = cols if vals.dtype == nl.float32 else cols // 2  # 32-bit words of a partition's values
    width = words + cols
    loc = _sb((P_MAX, width), nl.int32)
    nisa.dma_copy(dst=loc.view(vals.dtype)[0:P_MAX, 0:cols], src=vals.reshape((P_MAX, cols)))
    nisa.dma_copy(dst=loc[0:P_MAX, words:width], src=pos.reshape((P_MAX, cols)))
    pair = _sb((P_MAX, 2, width), nl.int32)
    nisa.tensor_copy(dst=pair[0:P_MAX, prg, 0:width], src=loc)
    nisa.sendrecv(src=loc, dst=pair[0:P_MAX, 1 - prg, 0:width], send_to_rank=1 - prg, recv_from_rank=1 - prg,
                  pipe_id=_PIPE_CAND)
    # Both programs write the same whole source. Bytes, because an HBM all-gather of 32-bit words is not bit-exact
    # (low bits came back rounded, as if through fp32)
    own = nl.ndarray((P_MAX, 2, 4 * width), dtype=nl.uint8, buffer=nl.shared_hbm, name=_uname("lc_gpair"))
    nisa.dma_copy(dst=own.view(nl.int32), src=pair)
    nisa.core_barrier(data=own, cores=(0, 1))
    n = P_MAX * 2 * 4 * width
    every = nl.ndarray((4, P_MAX, 2, 4 * width), dtype=nl.uint8, buffer=nl.shared_hbm, name=_uname("lc_gall"))
    ncc.all_gather(srcs=[own.reshape((1, n))], dsts=[every.reshape((4, n))], replica_group=chip_group,
                   collective_dim=0)
    nisa.core_barrier(data=every, cores=(0, 1))
    src = every.view(nl.int32)  # [rank, partition, program, words]
    sc, sw = cols // slots, words // slots
    cv = nl.ndarray((P_MAX, slots, LANES, sc), dtype=vals.dtype, buffer=nl.private_hbm)
    cp = nl.ndarray((P_MAX, slots, LANES, sc), dtype=nl.int32, buffer=nl.private_hbm)
    for r in range(4):
        for h in range(2):
            first = (r * P_MAX * 2 + h) * width
            for dst, n, o in ((cv.view(nl.int32), sw, 0), (cp, sc, words)):
                nisa.dma_copy(dst=dst.ap(pattern=[[slots * LANES * n, P_MAX], [LANES * n, slots], [1, n]],
                                         offset=(2 * r + h) * n),
                              src=src.ap(pattern=[[2 * width, P_MAX], [n, slots], [1, n]], offset=first + o))
    cv, cp = cv.reshape((ROWS, 16 * LANES * cols)), cp.reshape((ROWS, 16 * LANES * cols))
    return cv, cp, _count_bad(cp, LANES * cols, bound)


def _count_bad(cp, F: int, bound: int):
    """[128, 1] fp32 SBUF: per partition, how many of the gathered positions cp [8, 16 F] are not in [-1, bound). A
    corrupted exchange shows here; the host adds the counts up and logs them. |p - m| > h with m = (bound - 2) / 2 and
    h = bound / 2, in two engine operations."""
    ci = _sb((P_MAX, F), nl.int32)
    nisa.dma_copy(dst=ci, src=cp.reshape((P_MAX, F)))
    middle = _sb((P_MAX, 1))
    nisa.memset(dst=middle, value=-(bound - 2) / 2.0)
    d = _sb((P_MAX, F))
    nisa.activation(dst=d, op=nl.abs, data=ci, bias=middle)
    each = _sb((P_MAX, F))
    count = _sb((P_MAX, 1))
    nisa.tensor_scalar_reduce(dst=each, data=d, op0=nl.greater, operand0=bound / 2.0, reduce_op=nl.add,
                              reduce_res=count)
    return count


def _log2(x: int) -> int:
    r = x.bit_length() - 1
    assert x > 0 and (1 << r) == x, f"{x} is not a power of two"
    return r


def _plan(lens: nl.NkiTensor, W: int, NT: int):
    """Runtime trip counts from the slot's longest row (lens[7]; the rows are in position order): the tiles in use a
    lane, n = clamp(ceil(lens[7] / (8 W)), 1, NT), and flag_v = (2^(v-1) < n <= 2^v), one of which is 1: the select
    program. Returns n and the flags as scalars, and n as fp32 [128, 1] SBUF."""
    lf = _sb((P_MAX, 1))
    nisa.dma_copy(dst=lf, src=lens.ap(pattern=[[0, P_MAX], [1, 1]], offset=ROWS - 1), **_DMA)
    li = _sb((P_MAX, 1), nl.int32)
    nisa.tensor_copy(dst=li, src=lf)
    nisa.tensor_scalar(dst=li, data=li, op0=nl.add, operand0=8 * W - 1)
    nisa.tensor_scalar(dst=li, data=li, op0=nl.right_shift, operand0=_log2(8 * W))
    nf = _sb((P_MAX, 1))
    nisa.tensor_copy(dst=nf, src=li)
    nisa.tensor_scalar(dst=nf, data=nf, op0=nl.maximum, operand0=1.0, op1=nl.minimum, operand1=float(NT))
    ni = _sb((1, 1), nl.int32)
    nisa.tensor_copy(dst=ni, src=nf[0:1, 0:1])
    n = nisa.scalar_load(ni)
    flags = []
    for v in range(_log2(NT) + 1):
        a = _sb((1, 1))
        nisa.tensor_scalar(dst=a, data=nf[0:1, 0:1], op0=nl.greater, operand0=float(1 << (v - 1)) if v else 0.0)
        b = _sb((1, 1))
        nisa.tensor_scalar(dst=b, data=nf[0:1, 0:1], op0=nl.less_equal, operand0=float(1 << v))
        f = _sb((1, 1))
        nisa.tensor_tensor(dst=f, data1=a, data2=b, op=nl.multiply)
        fi = _sb((1, 1), nl.int32)
        nisa.tensor_copy(dst=fi, src=f)
        flags.append(nisa.scalar_load(fi))
    return n, flags, nf


def _sbz(shape, dtype=nl.float32):
    """SBUF tile used INSIDE a runtime loop / branch: allocated and DEFINED (memset) in the enclosing scope. Tiles
    allocated inside a runtime region (or only written there) were not reliably kept apart under SBUF pressure."""
    t = _sb(shape, dtype)
    nisa.memset(dst=t, value=0)
    return t


def _sel_tiles(k: int):
    """The tiles of one top-k, defined outside the runtime branches that use them."""
    kc = k // SNAKE_PARTITIONS
    i32, bf = nl.int32, nl.bfloat16
    return dict(val=_sbz((P_MAX, k), bf), idx=_sbz((P_MAX, k), nl.uint32), ii=_sbz((P_MAX, kc), i32),
                hi=_sbz((P_MAX, kc), i32), lo=_sbz((P_MAX, kc), i32), loc=_sbz((P_MAX, kc), i32),
                vs=_sbz((P_MAX, kc), bf), lf=_sbz((P_MAX, kc)), live=_sbz((P_MAX, kc), i32))


def _write_tile(buf, src, i, cw: int):
    """A lane tile of the 8 rows' scores or block maxima, src [8, 16 cw] SBUF -> the lane buffer: element q cw + c of row
    t at buf[16 t + q, i cw + c] (i: runtime tile index)."""
    n = buf.shape[1]
    nisa.dma_copy(dst=buf.ap(pattern=[[SNAKE_PARTITIONS * n, ROWS], [n, SNAKE_PARTITIONS], [1, cw]], offset=0,
                             scalar_offset=i * cw, indirect_dim=1),
                  src=src.reshape((ROWS, SNAKE_PARTITIONS, cw)), **_HW)


def _topk_publish(t, snake: nl.NkiTensor, n: int, k: int, c0: int, w: int, lane: int):
    """top-k of each row's snake (a column range [c0, c0 + n/16) of the tile-blocked lane buffer, n live entries)
    -> (values t["vs"] [128, k/16] bf16, GLOBAL positions [128, k/16] int32, -1 for a dead (<= -BIG/2) slot).
    Snake position s -> partition q = s % 16, column col = c0 + s // 16 -> tile col // cw, tile-local q cw + col % cw
    (cw = w / 16) -> global ((tile << 3) | lane) w + q cw + col % cw (bitwise; for one tile = the static kernel's
    blocked candidate index)."""
    k_cols = k // SNAKE_PARTITIONS
    cw = w // SNAKE_PARTITIONS
    lw, lcw = _log2(w), _log2(cw)
    nisa.topk(val_dst=t["val"][:, 0:k], idx_dst=t["idx"][:, 0:k], src=snake, n=n)
    ii, q, col, g = t["ii"], t["hi"], t["lo"], t["loc"]
    nisa.dma_copy(dst=ii, src=t["idx"][0:P_MAX, 0:k_cols], **_DYN)  # DMA: ordered after the GpSimd write
    nisa.tensor_scalar(dst=ii, data=ii, op0=nl.minimum, operand0=n - 1, op1=nl.maximum, operand1=0)
    nisa.tensor_scalar(dst=q, data=ii, op0=nl.bitwise_and, operand0=SNAKE_PARTITIONS - 1)
    nisa.tensor_scalar(dst=col, data=ii, op0=nl.right_shift, operand0=4)
    if c0:
        nisa.tensor_scalar(dst=col, data=col, op0=nl.add, operand0=c0)
    # g = (col >> lcw) << (lw + 3)  |  q << lcw  |  col & (cw - 1)  |  lane w
    nisa.tensor_scalar(dst=g, data=col, op0=nl.right_shift, operand0=lcw)
    nisa.tensor_scalar(dst=g, data=g, op0=nl.left_shift, operand0=lw + 3)
    nisa.tensor_scalar(dst=q, data=q, op0=nl.left_shift, operand0=lcw)
    nisa.tensor_tensor(dst=g, data1=g, data2=q, op=nl.bitwise_or)
    nisa.tensor_scalar(dst=col, data=col, op0=nl.bitwise_and, operand0=cw - 1)
    nisa.tensor_tensor(dst=g, data1=g, data2=col, op=nl.bitwise_or)
    if lane:
        nisa.tensor_scalar(dst=g, data=g, op0=nl.bitwise_or, operand0=lane * w)
    nisa.dma_copy(dst=t["vs"], src=t["val"][0:P_MAX, 0:k_cols], **_DYN)  # DMA read of the GpSimd tile
    nisa.tensor_scalar(dst=t["lf"], data=t["vs"], op0=nl.greater, operand0=-0.5 * BIG)
    nisa.tensor_copy(dst=t["live"], src=t["lf"])
    nisa.tensor_scalar(dst=g, data=g, op0=nl.add, operand0=1)
    nisa.tensor_tensor(dst=g, data1=g, data2=t["live"], op=nl.multiply)
    nisa.tensor_scalar(dst=g, data=g, op0=nl.subtract, operand0=1)
    return t["vs"], g


def _select_into(tiles, snake, n: int, k: int, w: int, lane: int, out_v, out_p, dead=None):
    """Top-k of the first n (a power of two) entries of each row of the lane buffer ``snake`` [128, *] SBUF -> values and
    global positions in out_v / out_p [128, slots * k / 16] SBUF, one slot a chunk of TOPK_SEL_MAX entries (the merge
    takes the union); slots past the prefix get ``dead`` (-BIG, -1). It runs inside a runtime branch, so it reads and
    writes only SBUF that is defined outside: branches that ended with DMAs, or read HBM written by the loop, raced."""
    k_cols = k // SNAKE_PARTITIONS
    sz = min(n, TOPK_SEL_MAX)
    cols = sz // SNAKE_PARTITIONS
    assert n // sz <= len(tiles), (n, len(tiles))
    for c, t in enumerate(tiles):
        if c < n // sz:
            vs, g = _topk_publish(t, snake[0:P_MAX, c * cols:(c + 1) * cols], sz, k, c * cols, w, lane)
        else:
            vs, g = dead
        cs = slice(c * k_cols, (c + 1) * k_cols)
        nisa.tensor_copy(dst=out_v[0:P_MAX, cs], src=vs, engine=nisa.engine.vector)
        nisa.tensor_copy(dst=out_p[0:P_MAX, cs], src=g, engine=nisa.engine.vector)


def select_candidates(q_t, head_w, idxk_cache, lens, lane: int, candidates, KL: int, chip_group: ReplicaGroup):
    """The 512 best of the keys in layer 20's candidate blocks (``select``'s second result).

    A row has 2,048 candidate blocks of 8 keys. Lane l scores the blocks in columns [16 l, 16 l + 16) of each of the
    row's 16 merge partitions: 2,048 keys a row and lane at every context length, which is also the number of
    candidates the merge takes from a lane, so there is no loop over the context and no top-k in the lane.

    Per row: one indirect gather of its key rows (partition 8 b + j holds key j of block (b, column c)), transposes to
    K^T, then per 4 tiles of 128 keys four column-tiled q.k matmuls (the row's 32 heads on PE columns 32 i for key tile
    i), relu, and one head sum with the row's block-diagonal weights. The scores stay fp32 up to the exact cut
    (idx_exact.py).

    head_w: head_weights(). Returns (positions_km [128, 8, 4] int32: a row's keys, key-major, -1 none; bad count)."""
    sel, selrep = candidates
    NB = CAND_BLOCKS // LANES // SNAKE_PARTITIONS  # 16 block columns of a merge partition for this lane
    NKT = SNAKE_PARTITIONS  # 16 key tiles of 128 keys a row
    # this lane's blocks of every row: bl[16 t + q, c] = sel[t, q, 16 lane + c]
    bl = _sb((P_MAX, NB), nl.int32)
    nisa.dma_copy(dst=bl, src=sel.reshape((P_MAX, CAND_BLOCKS // SNAKE_PARTITIONS))[0:P_MAX, NB * lane:NB * (lane + 1)], **_DMA)
    validi = _sb((P_MAX, NB), nl.int32)
    nisa.tensor_scalar(dst=validi, data=bl, op0=nl.greater_equal, operand0=0)
    validf = _sb((P_MAX, NB))
    nisa.tensor_copy(dst=validf, src=validi)
    b8 = _sb((P_MAX, NB), nl.int32)  # first key of the block (0 for a missing one)
    nisa.tensor_scalar(dst=b8, data=bl, op0=nl.maximum, operand0=0)
    nisa.tensor_scalar(dst=b8, data=b8, op0=nl.left_shift, operand0=3)
    # positions in the candidate layout: pos[16 t + q, 8 c + j] = 8 block + j
    j8 = _sb((P_MAX, NB * CAND_BS), nl.int32)
    nisa.iota(dst=j8, pattern=[[1, NB * CAND_BS]], offset=0, channel_multiplier=0)
    nisa.tensor_scalar(dst=j8, data=j8, op0=nl.bitwise_and, operand0=CAND_BS - 1)
    pos = _sb((P_MAX, NB * CAND_BS), nl.int32)
    nisa.tensor_tensor(dst=pos.reshape((P_MAX, NB, CAND_BS)), data1=j8.reshape((P_MAX, NB, CAND_BS)),
                       data2=b8.reshape((P_MAX, NB, 1)).broadcast(2, CAND_BS), op=nl.bitwise_or)
    posf = _sb((P_MAX, NB * CAND_BS))
    nisa.tensor_copy(dst=posf, src=pos)
    lenp = _sb((P_MAX, 1))  # the row's visible keys on its 16 partitions
    for t in range(ROWS):  # (an HBM pattern's outer dimension must match the destination's partitions)
        nisa.dma_copy(dst=lenp[SNAKE_PARTITIONS * t:SNAKE_PARTITIONS * (t + 1), 0:1],
                      src=lens.ap(pattern=[[0, SNAKE_PARTITIONS], [1, 1]], offset=t), **_DMA)
    live = _sb((P_MAX, NB * CAND_BS))
    nisa.tensor_scalar(dst=live, data=posf, op0=nl.less, operand0=lenp)
    nisa.tensor_tensor(dst=live.reshape((P_MAX, NB, CAND_BS)), data1=live.reshape((P_MAX, NB, CAND_BS)),
                       data2=validf.reshape((P_MAX, NB, 1)).broadcast(2, CAND_BS), op=nl.multiply)
    mneg = _sb((P_MAX, NB * CAND_BS))  # 0 live, -BIG dead
    nisa.tensor_scalar(dst=mneg, data=live, op0=nl.subtract, operand0=1.0, op1=nl.multiply, operand1=BIG)
    livei = _sb((P_MAX, NB * CAND_BS), nl.int32)
    nisa.tensor_copy(dst=livei, src=live)
    pout = _sb((P_MAX, NB * CAND_BS), nl.int32)  # (pos + 1) * live - 1: -1 for a dead candidate
    nisa.tensor_scalar(dst=pout, data=pos, op0=nl.add, operand0=1)
    nisa.tensor_tensor(dst=pout, data1=pout, data2=livei, op=nl.multiply)
    nisa.tensor_scalar(dst=pout, data=pout, op0=nl.subtract, operand0=1)
    # gather offsets. The gather flattens its offset tile column-major and fills the destination row-major per
    # partition, so key (p' = 8 b + j, c') of row t is read through offs[16 j + c', b] = 8 block(q = c', col = b) + j:
    # the row's [16 q, 16 col] block tile replicated on the 8 partition groups j, plus j
    # (selrep [8 t, 8 j, 16 q, 128] = sel replicated on the 8 groups j, written once by layer 20: one DMA brings
    # every row's [128 = 16 j + q, 16] block tile on chip)
    jp = _sb((P_MAX, ROWS * NB), nl.int32)
    nisa.iota(dst=jp, pattern=[[0, ROWS * NB]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=jp, data=jp, op0=nl.right_shift, operand0=4)
    oi = _sb((P_MAX, ROWS, NB), nl.int32)
    nisa.dma_copy(dst=oi, src=selrep.ap(pattern=[[CAND_BLOCKS // SNAKE_PARTITIONS, P_MAX], [CAND_BS * CAND_BLOCKS, ROWS], [1, NB]],
                                        offset=NB * lane), **_DMA)
    oi2 = oi.reshape((P_MAX, ROWS * NB))
    nisa.tensor_scalar(dst=oi2, data=oi2, op0=nl.maximum, operand0=0)
    nisa.tensor_scalar(dst=oi2, data=oi2, op0=nl.left_shift, operand0=3)
    nisa.tensor_tensor(dst=oi2, data1=oi2, data2=jp, op=nl.bitwise_or)
    ou = _sb((P_MAX, ROWS, NB), nl.uint32)
    nisa.tensor_copy(dst=ou, src=oi)
    raws = nl.ndarray((P_MAX, NB * CAND_BS), dtype=nl.float32, buffer=nl.private_hbm)  # head sums, candidate layout
    kgs = [_sb((P_MAX, NKT, IDX_D), nl.bfloat16) for _ in range(2)]
    kts = [_sb((P_MAX, NKT, P_MAX), nl.bfloat16) for _ in range(2)]

    def load(t):
        kg = kgs[t % 2]
        nisa.dma_copy(dst=kg, src=idxk_cache.ap(pattern=[[IDX_D, P_MAX * NKT], [1, IDX_D]], offset=0,
                                                     vector_offset=ou[0:P_MAX, t, 0:NB], indirect_dim=0))
        kt = kts[t % 2]
        for c0 in range(0, NKT, 8):
            tp = nl.ndarray((P_MAX, 8, P_MAX), dtype=nl.bfloat16, buffer=nl.psum)
            for c in range(8):
                nisa.nc_transpose(dst=tp[0:P_MAX, c, 0:P_MAX], data=kg[0:P_MAX, c0 + c, 0:IDX_D])
            nisa.tensor_copy(dst=kt[0:P_MAX, c0:c0 + 8, 0:P_MAX], src=tp)
        return kt

    def score(t, kt):
        g, ti = t // 4, t % 4
        # block-diagonal head weights hw[32 i + h, i] = w[t, h] / 64 in a 32-column stationary (PE column tiles are
        # 32 wide), so the head sum of key-tile group sgrp lands on PSUM partitions 32 sgrp + i
        hw = _sb((P_MAX, IDX_H), nl.bfloat16)
        nisa.memset(dst=hw, value=0.0)
        for i in range(4):
            nisa.tensor_copy(dst=hw[i * IDX_H:(i + 1) * IDX_H, i:i + 1], src=head_w[i * IDX_H:(i + 1) * IDX_H, t:t + 1])
        stall = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.psum)
        for sgrp in range(NKT // 4):
            raw = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.psum)
            for i in range(4):
                nisa.nc_matmul(dst=raw[i * IDX_H:(i + 1) * IDX_H, 0:P_MAX],
                               stationary=q_t[0:IDX_D, g, ti * IDX_H:(ti + 1) * IDX_H],
                               moving=kt[0:P_MAX, 4 * sgrp + i, 0:P_MAX], tile_position=(0, i * IDX_H),
                               tile_size=(IDX_D, IDX_H), accumulate=False)
            relu = _sb((P_MAX, P_MAX), nl.bfloat16)
            nisa.activation(dst=relu, op=nl.relu, data=raw)
            nisa.nc_matmul(dst=stall[sgrp * IDX_H:(sgrp + 1) * IDX_H, 0:P_MAX], stationary=hw, moving=relu,
                           tile_position=(0, sgrp * IDX_H), tile_size=(P_MAX, IDX_H), accumulate=False)
        # partitions 32 sgrp + i -> the candidate layout's partitions 16 t + 4 sgrp + i: SBUF partitions cannot be
        # remapped on chip (and a 4-partition engine access must start at a multiple of 32), so through private HBM
        stsb = _sb((P_MAX, P_MAX))
        nisa.tensor_copy(dst=stsb, src=stall)
        for sgrp in range(NKT // 4):
            p0 = SNAKE_PARTITIONS * t + 4 * sgrp
            nisa.dma_copy(dst=raws[p0:p0 + 4, 0:P_MAX], src=stsb[sgrp * IDX_H:sgrp * IDX_H + 4, 0:P_MAX], **_DMA)

    cur = load(0)  # software pipeline: row t + 1's gather and transposes are issued before row t's scoring
    for t in range(ROWS):
        nxt = load(t + 1) if t + 1 < ROWS else None
        score(t, cur)
        cur = nxt
    k_cols = NB * CAND_BS
    rawsb = _sb((P_MAX, k_cols))
    nisa.dma_copy(dst=rawsb, src=raws, **_DMA)
    lvs = _sb((P_MAX, k_cols))  # mask + score kept in FP32 (-BIG + score is exactly -BIG)
    nisa.tensor_tensor(dst=lvs, data1=mneg, data2=rawsb, op=nl.add)
    lv = nl.ndarray((P_MAX, k_cols), dtype=nl.float32, buffer=nl.private_hbm)
    lp = nl.ndarray((P_MAX, k_cols), dtype=nl.int32, buffer=nl.private_hbm)
    nisa.dma_copy(dst=lv, src=lvs)
    nisa.dma_copy(dst=lp, src=pout)
    lv, lp = lv.reshape((ROWS, SNAKE_PARTITIONS, k_cols)), lp.reshape((ROWS, SNAKE_PARTITIONS, k_cols))
    cv, cp, bad = _gather_lanes(lv, lp, k_cols * SNAKE_PARTITIONS // TOPK, chip_group, 8 * KL)
    F = cv.shape[1] // SNAKE_PARTITIONS
    v = _sb((P_MAX, F))
    nisa.dma_copy(dst=v, src=cv.reshape((P_MAX, F)))
    pi = _sb((P_MAX, F), nl.int32)
    nisa.dma_copy(dst=pi, src=cp.reshape((P_MAX, F)))
    pf = _sb((P_MAX, F))
    nisa.tensor_copy(dst=pf, src=pi)
    selv = idx_exact.exact_topk(v, pf, TOPK, idx_exact.consts())
    cv = nl.ndarray((ROWS, SNAKE_PARTITIONS * F), dtype=nl.bfloat16, buffer=nl.private_hbm)
    nisa.dma_copy(dst=cv.reshape((P_MAX, F)), src=selv)
    _, positions_km = indexer_topk_merge(cv, cp, TOPK, rows_contiguous=True, publish_key_major=True)
    return positions_km, bad


def select(
    q_t: nl.NkiTensor,  # [128, 2, 128] bf16 SBUF (idx_query)
    head_w: nl.NkiTensor,  # [128, 8] bf16 SBUF (head_weights)
    idxk_cache: nl.NkiTensor,  # [Nc, 128] bf16 HBM
    lens: nl.NkiTensor,  # [8, 1] fp32 HBM: keys visible to each row, non-decreasing over rows
    lane: int,  # this program's lane in the chip (0 .. 7)
    KL: int,  # keys a lane (Nc / 8)
    W: int,  # keys of a lane tile
    chip_group: ReplicaGroup,
    last_blk: nl.NkiTensor = None,  # [8, 1] fp32 HBM, the block of the newest key: also return the candidate blocks
):
    """The 512 best keys of each row among all keys below its length.

    Global tile j (keys [j W, (j + 1) W)) is tile j // 8 of lane j % 8. A lane scores its first n = ceil(lens[7] / 8 W)
    tiles, so the work follows the length and is even over the lanes. There is one select program per power-of-two
    prefix of the lane buffer; the smallest that holds the n tiles runs, in a loop of 0 or 1 trips. The tiles it reads
    past n are set to -BIG first: they hold an earlier request's scores.

    Returns (positions_km [128, 8, 4] int32: a row's keys, key-major, -1 none; candidate blocks for
    ``select_candidates`` or None; bad counts)."""
    assert KL % W == 0 and W % CHUNK == 0 and W % (SNAKE_PARTITIONS * CAND_BS) == 0, (KL, W)
    with_blocks = last_blk is not None
    NT, Wb, NBL = KL // W, W // CAND_BS, KL // CAND_BS
    kloc = min(CAND_BLOCKS, NBL)
    RS, RB = KL // SNAKE_PARTITIONS, NBL // SNAKE_PARTITIONS
    CW, CWB = W // SNAKE_PARTITIONS, Wb // SNAKE_PARTITIONS
    scores = nl.ndarray((P_MAX, RS), dtype=nl.bfloat16, buffer=nl.private_hbm)
    blocks = nl.ndarray((P_MAX, RB), dtype=nl.bfloat16, buffer=nl.private_hbm) if with_blocks else None
    n, flags, nf = _plan(lens, W, NT)

    nsub = W // CHUNK
    UT = min(max(1, IDX_TILE // W) * _UNROLL, NT)
    n_it = (n + (UT - 1)) // UT
    T_kt = [_sbz((IDX_D, CHUNK), nl.bfloat16) for _ in range(nsub)]
    T_raw = [nl.ndarray((P_MAX, CHUNK), dtype=nl.float32, buffer=nl.psum) for _ in range(2)]
    T_relu = [_sbz((P_MAX, CHUNK), nl.bfloat16) for _ in range(2)]
    ln = _sb((ROWS, 1))
    nisa.dma_copy(dst=ln, src=lens[0:ROWS, 0:1], **_DMA)
    rel = _sb((ROWS, 1))  # loop-carried: the row's length minus the current tile's first key
    nisa.tensor_scalar(dst=rel, data=ln, op0=nl.subtract, operand0=float(lane * W))
    keypos = _sb((ROWS, W))
    nisa.iota(dst=keypos, pattern=[[1, W]], offset=0, channel_multiplier=0)
    hw = []  # row group g's head weights in columns 4 g .. 4 g + 3 of an 8-column stationary, zero elsewhere
    for g in range(2):
        h = _sb((P_MAX, ROWS), nl.bfloat16)
        nisa.memset(dst=h, value=0.0)
        for i in range(4):
            t = 4 * g + i
            nisa.tensor_copy(dst=h[i * IDX_H:(i + 1) * IDX_H, t:t + 1], src=head_w[i * IDX_H:(i + 1) * IDX_H, t:t + 1])
        hw.append(h)
    T_st = [nl.ndarray((ROWS, CHUNK), dtype=nl.float32, buffer=nl.psum) for _ in range(2)]
    T_m = [_sbz((ROWS, CHUNK)) for _ in range(2)]
    T_sb = [_sbz((ROWS, W), nl.bfloat16) for _ in range(UT)]
    if with_blocks:
        lb = _sb((ROWS, 1))
        nisa.dma_copy(dst=lb, src=last_blk[0:ROWS, 0:1], **_DMA)
        relb = _sb((ROWS, 1))
        nisa.tensor_scalar(dst=relb, data=lb, op0=nl.subtract, operand0=float(lane * Wb))
        blkpos = _sb((ROWS, Wb))
        nisa.iota(dst=blkpos, pattern=[[1, Wb]], offset=0, channel_multiplier=0)
        T_bm = [_sbz((ROWS, CHUNK // CAND_BS)) for _ in range(2)]
        T_pin = [_sbz((ROWS, CHUNK // CAND_BS)) for _ in range(2)]
        T_bb = [_sbz((ROWS, Wb), nl.bfloat16) for _ in range(UT)]

    def score_tile(i, u):
        base = i * (8 * W) + lane * W
        sbt = T_sb[u]
        for sub in range(nsub):
            c0 = sub * CHUNK
            kt = T_kt[sub]
            nisa.dma_transpose(
                kt.reshape((IDX_D, CHUNK // 16, 1, 16)),
                idxk_cache.ap(pattern=[[IDX_D, 16], [16 * IDX_D, CHUNK // 16], [1, 1], [1, IDX_D]],
                              offset=c0 * IDX_D, scalar_offset=base, indirect_dim=0),
                **_HW,
            )
            # the second q.k runs under the first relu; the head sums accumulate over the two row groups
            for g in range(2):
                nisa.nc_matmul(dst=T_raw[g], stationary=q_t[0:IDX_D, g, 0:P_MAX], moving=kt, accumulate=False)
            for g in range(2):
                nisa.activation(dst=T_relu[g], op=nl.relu, data=T_raw[g])
            st = T_st[sub % 2]
            for g in range(2):
                nisa.nc_matmul(dst=st, stationary=hw[g], moving=T_relu[g], accumulate=(g > 0))
            m = T_m[sub % 2]
            nisa.tensor_scalar(dst=m, data=keypos[0:ROWS, c0:c0 + CHUNK], op0=nl.less, operand0=rel,
                               op1=nl.subtract, operand1=1.0)
            nisa.scalar_tensor_tensor(dst=sbt[0:ROWS, c0:c0 + CHUNK], data=m, op0=nl.multiply, operand0=BIG,
                                      op1=nl.add, operand1=st)
            if with_blocks:
                b0, nb = c0 // CAND_BS, CHUNK // CAND_BS
                bm, pin = T_bm[sub % 2], T_pin[sub % 2]
                nisa.tensor_reduce(dst=bm, op=nl.maximum,
                                   data=sbt.reshape((ROWS, W // CAND_BS, CAND_BS))[0:ROWS, b0:b0 + nb, 0:CAND_BS], axis=2)
                nisa.tensor_scalar(dst=pin, data=blkpos[0:ROWS, b0:b0 + nb], op0=nl.equal, operand0=relb,
                                   op1=nl.multiply, operand1=2.0 * BIG)
                nisa.tensor_tensor(dst=T_bb[u][0:ROWS, b0:b0 + nb], data1=bm, data2=pin, op=nl.add)
        _write_tile(scores, sbt, i, CW)
        nisa.tensor_scalar(dst=rel, data=rel, op0=nl.subtract, operand0=float(8 * W))
        if with_blocks:
            _write_tile(blocks, T_bb[u], i, CWB)
            nisa.tensor_scalar(dst=relb, data=relb, op0=nl.subtract, operand0=float(8 * Wb))

    def score_group(j):
        for u in range(UT):
            score_tile(j * UT + u, u)

    nl.fori_loop(0, n_it, score_group)

    k_cols, bcols = TOPK // SNAKE_PARTITIONS, kloc // SNAKE_PARTITIONS
    NCH = max(1, KL // TOPK_SEL_MAX)
    dv = _sb((P_MAX, k_cols), nl.bfloat16)
    nisa.memset(dst=dv, value=-BIG)
    dp = _sb((P_MAX, k_cols), nl.int32)
    nisa.memset(dst=dp, value=-1)
    outs_m = (_sbz((P_MAX, NCH * k_cols), nl.bfloat16), _sbz((P_MAX, NCH * k_cols), nl.int32))
    sel_m = [_sel_tiles(TOPK) for _ in range(NCH)]
    if with_blocks:
        assert NBL <= TOPK_SEL_MAX, NBL
        outs_b = (_sbz((P_MAX, bcols), nl.bfloat16), _sbz((P_MAX, bcols), nl.int32))
        sel_b = [_sel_tiles(kloc)]
    # The loop's DMA writes are ordered against the next iteration, which overwrites their source, but not against the
    # code after the loop: the last tiles are written once more here, from the tiles that still hold them. Then the
    # whole lane buffer is read by a static DMA, which waits for the static writes.
    for u in range(UT):
        last = (n_it - 1) * UT + u
        _write_tile(scores, T_sb[u], last, CW)
        if with_blocks:
            _write_tile(blocks, T_bb[u], last, CWB)
    snake = _sb((P_MAX, RS), nl.bfloat16)
    nisa.dma_copy(dst=snake, src=scores)
    parts = [(snake, RS, CW)]
    if with_blocks:
        snake_b = _sb((P_MAX, RB), nl.bfloat16)
        nisa.dma_copy(dst=snake_b, src=blocks)
        parts.append((snake_b, RB, CWB))
    # the tiles that were not scored -> -BIG (overwritten, not added: the buffer may hold NaN)
    mc = 2048
    io = _sb((P_MAX, mc))
    nisa.iota(dst=io, pattern=[[1, mc]], offset=0, channel_multiplier=0)
    for buf, cols, cw in parts:
        thr = _sb((P_MAX, 1))
        nisa.tensor_scalar(dst=thr, data=nf, op0=nl.multiply, operand0=float(cw))
        for c0 in range(0, cols, mc):
            c = min(mc, cols - c0)
            th = _sb((P_MAX, 1))
            nisa.tensor_scalar(dst=th, data=thr, op0=nl.subtract, operand0=float(c0))
            unused = _sb((P_MAX, mc), nl.uint8)
            nisa.tensor_scalar(dst=unused[0:P_MAX, 0:c], data=io[0:P_MAX, 0:c], op0=nl.greater_equal, operand0=th)
            nisa.tensor_copy_predicated(dst=buf[0:P_MAX, c0:c0 + c], src=-BIG, predicate=unused[0:P_MAX, 0:c])
    for v, flag in enumerate(flags):

        def prefix(_, nv=W << v):
            _select_into(sel_m, snake, nv, TOPK, W, lane, *outs_m, dead=(dv, dp))
            if with_blocks:
                _select_into(sel_b, snake_b, min(NBL, max(kloc, nv // CAND_BS)), kloc, Wb, lane, *outs_b)

        nl.fori_loop(0, flag, prefix)

    def publish(outs):
        res = []
        for t in outs:
            h = nl.ndarray(t.shape, dtype=t.dtype, buffer=nl.private_hbm)
            nisa.dma_copy(dst=h, src=t)
            res.append(h.reshape((ROWS, SNAKE_PARTITIONS, t.shape[1])))
        return res

    lv, lp = publish(outs_m)
    if with_blocks:
        lbv, lbp = publish(outs_b)
    cv, cp, bad = _gather_lanes(lv, lp, NCH, chip_group, 8 * KL)
    _, positions_km = indexer_topk_merge(cv, cp, TOPK, rows_contiguous=True, publish_key_major=True)
    if not with_blocks:
        return positions_km, None, [bad]
    bcv, bcp, bad_b = _gather_lanes(lbv, lbp, 1, chip_group, 8 * NBL)
    sel = indexer_topk_merge(bcv, bcp, CAND_BLOCKS, rows_contiguous=True)  # [8, 16, 128] block ids
    # and once more replicated on 8 partition groups, the layout of the gather offsets in select_candidates
    cols = CAND_BLOCKS // SNAKE_PARTITIONS
    selrep = nl.ndarray((ROWS, CAND_BS, SNAKE_PARTITIONS, cols), dtype=nl.int32, buffer=nl.private_hbm)
    for j in range(CAND_BS):
        nisa.dma_copy(dst=selrep[0:ROWS, j, 0:SNAKE_PARTITIONS, 0:cols], src=sel)
    return positions_km, (sel, selrep), [bad, bad_b]

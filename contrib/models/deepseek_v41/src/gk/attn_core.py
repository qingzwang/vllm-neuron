# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 decode attention, part C ("core"): sparse attention + grouped LoRA output projection.

Head-split over the chip's 8 lanes: lane l = 2 * (rank in chip) + program owns o_group l = heads 8l .. 8l+7 for all
8 rows of the slot (inference/model.py Attention.forward, kernel.sparse_attn):

    q      = rope(wq_b_l(act_quant(qr)))                      [8 rows, 8 heads, 512]
    keys   = window ring (136 slots, per-row additive mask) + 512 compressed keys per row (indexer positions)
    o      = softmax_sink(q k^T / sqrt(512)) v   (v = k; sink adds exp(sink - max) to the denominator)
    o      = act_quant(rope^-1(o))                             (FP8 block 32)
    lora_l = o_l @ wo_a_l^T                                    [8, 1024] bf16 (group-local, no exchange)
    part_l = act_quant(lora_l) @ wo_b[:, 1024 l : 1024 (l+1)]^T  [8, 5120] fp32 partial
    out    = sum over lanes: program pair swaps column halves, then a row ReduceScatter over the chip
             -> this rank's 2 rows, this program's column half (lane-owned rows in shared HBM)

Compressed keys of a row are gathered key-major by one batched indirect DMA (offsets offs[p, c] = L[c*128 + p]);
the gather flattens its offset tile column-major and walks the destination row-major per partition, so tile
(p', c') holds L[p'*4 + c'] and the validity mask is loaded in that order. Invalid slots (-1) are clamped to row 0
and masked in the score.
"""


import nki.isa as nisa
import nki.language as nl
import nki.collectives as ncc
from nki.collectives import ReplicaGroup

from . import fq
from .nk import unique_name

P_MAX = 128
ROWS = 8
T_SHARD = 2
H = 5120
QL = 1280
HD = 512
RD = 64
NH_LANE = 8
OL = 1024  # o_lora_rank
TOPK = 512
WIN = 136
KA, KB = NH_LANE * HD // P_MAX, OL // P_MAX  # 128-row tiles of wo_a's and wo_b's inputs
_DMA = {"dge_mode": nisa.dge_mode.none}
_PIPE_OUT = 23
_PIPE_RLQ, _PIPE_RLO = 26, 27


def _sb(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _scale_rows(s_hbm: nl.NkiTensor, n: int):
    """A scale row [n] fp32 HBM -> [8, n] SBUF."""
    t = _sb((ROWS, n))
    nisa.dma_copy(dst=t, src=s_hbm.ap(pattern=[[0, ROWS], [1, n]]), **_DMA)
    return t


def _evac(dst, ps, scale, cols):
    """PSUM -> SBUF, times the column scales of FP8 weights."""
    if scale is None:
        nisa.tensor_copy(dst=dst, src=ps)
    else:
        nisa.tensor_tensor(dst=dst, data1=ps, data2=scale[0:ROWS, cols], op=nl.multiply)


def _q_proj(qr: nl.NkiTensor, w: nl.NkiTensor, scale, cos_q, sin_q, hook=None):
    """q [8 rows, 8 heads, 512] bf16 SBUF = rope(qr @ wq_b), w: this lane's wq_b [128, 10, 4096] in SBUF. ``hook(n, matmul)`` is
    called after matmul group n: independent work ordered on it."""
    KQ = QL // P_MAX
    pst = nl.ndarray((P_MAX, KQ, ROWS), dtype=nl.bfloat16, buffer=nl.psum)
    for c in range(KQ):
        nisa.nc_transpose(dst=pst[0:P_MAX, c, 0:ROWS], data=qr[0:ROWS, c * P_MAX:(c + 1) * P_MAX])
    xt = _sb((P_MAX, KQ, ROWS), nl.bfloat16)
    nisa.tensor_copy(dst=xt, src=pst)
    sc = _scale_rows(scale, NH_LANE * HD) if scale is not None else None
    q = _sb((ROWS, NH_LANE, HD), nl.bfloat16)
    qf = q.reshape((ROWS, NH_LANE * HD))
    for n in range(NH_LANE * HD // 512):
        ps = nl.ndarray((ROWS, 512), dtype=nl.float32, buffer=nl.psum)
        for c in range(KQ):
            mm = nisa.nc_matmul(dst=ps, stationary=xt[0:P_MAX, c, 0:ROWS], moving=w[0:P_MAX, c, n * 512:(n + 1) * 512],
                                accumulate=(c > 0))
        if hook is not None:
            hook(n, mm)
        _evac(qf[0:ROWS, n * 512:(n + 1) * 512], ps, sc, slice(n * 512, (n + 1) * 512))
    fq.rope_tail(q, cos_q, sin_q, RD)
    return q


def _key_major_to_kt(k_sb, ntiles: int, nkeys_last: int = P_MAX):
    """k_sb [128 keys, ntiles, 512] bf16 -> K^T [128 dims, 4 chunks, ntiles*128 keys] bf16 SBUF."""
    kt = _sb((P_MAX, HD // P_MAX, ntiles * P_MAX), nl.bfloat16)
    for tl in range(ntiles):
        nk = nkeys_last if tl == ntiles - 1 else P_MAX
        ps = nl.ndarray((P_MAX, HD // P_MAX, P_MAX), dtype=nl.bfloat16, buffer=nl.psum)
        for d in range(HD // P_MAX):
            nisa.nc_transpose(dst=ps[0:P_MAX, d, 0:nk], data=k_sb[0:nk, tl, d * P_MAX:(d + 1) * P_MAX])
        nisa.tensor_copy(dst=kt[0:P_MAX, 0:HD // P_MAX, tl * P_MAX:tl * P_MAX + nk], src=ps[0:P_MAX, 0:HD // P_MAX, 0:nk])
    return kt


def gather_sinks(sinks: nl.NkiTensor, chip_group: ReplicaGroup):
    """Once a call: every layer's sinks of the chip's 64 heads. sinks [NL, 2, 8] fp32 HBM (this
    rank's two lanes) -> [NL, 64] fp32 private HBM (head = 16 rank + 8 program + h). Chip all-gather shared HBM ->
    shared HBM between core barriers, uint8-typed (an HBM all-gather of 32-bit words is not bit-exact, indexer); both
    programs write the same source bytes, and the reader is a DMA of this program issued after its own collective."""
    NL = sinks.shape[0]
    own = nl.ndarray((NL, 2, 4 * NH_LANE), dtype=nl.uint8, buffer=nl.shared_hbm, name=unique_name("attn_rl_sk"))
    nisa.dma_copy(dst=own.view(nl.float32), src=sinks, **_DMA)
    nisa.core_barrier(data=own, cores=(0, 1))
    nb = NL * 2 * 4 * NH_LANE
    allg = nl.ndarray((4, nb), dtype=nl.uint8, buffer=nl.shared_hbm, name=unique_name("attn_rl_skg"))
    ncc.all_gather(srcs=[own.reshape((1, nb))], dsts=[allg], replica_group=chip_group, collective_dim=0)
    nisa.core_barrier(data=allg, cores=(0, 1))
    av = allg.view(nl.float32).reshape((4, NL, 2 * NH_LANE))
    out = nl.ndarray((NL, 8 * NH_LANE), dtype=nl.float32, buffer=nl.private_hbm)
    for k in range(4):
        nisa.dma_copy(dst=out[0:NL, 2 * NH_LANE * k:2 * NH_LANE * (k + 1)], src=av[k], **_DMA)
    return out


def _row_loads(lane: int, live: int, after, sinks_rl, win_cache, win_mask, cos_q, sin_q, positions_km):
    """The loads of lane t (< live), which attends row t with the chip's 64 heads on 64 partitions: the row's window mask
    and RoPE, the 64 sinks, the window keys, the row's selection. Each waits for ``after``, a wq_b matmul: the static
    loads of a program are issued from one queue in order, and a small load that waits for nothing could end up in
    front of the wq_b weights and hold them (14 - 17 us a layer)."""
    if lane >= live:
        return None
    t = lane
    R64 = 8 * NH_LANE

    def ld(dst, src):
        nisa.dma_copy(dst=dst, src=src, **_DMA).depends_on(after, kind=nisa.dependency.runtime)

    sg, L = sinks_rl
    sk = _sb((R64, 1))
    ld(sk, sg.ap(pattern=[[1, R64], [1, 1]], offset=R64 * L))
    wm = _sb((R64, WIN))
    ld(wm, win_mask.ap(pattern=[[0, R64], [1, WIN]], offset=WIN * t))
    ct = _sb((R64, RD // 2)); st = _sb((R64, RD // 2))
    ld(ct, cos_q.ap(pattern=[[0, R64], [1, RD // 2]], offset=RD // 2 * t))
    ld(st, sin_q.ap(pattern=[[0, R64], [1, RD // 2]], offset=RD // 2 * t))
    wk = _sb((P_MAX, 2, HD), nl.bfloat16)
    ld(wk[0:P_MAX, 0, 0:HD], win_cache[0:P_MAX, 0:HD])
    ld(wk[0:WIN - P_MAX, 1, 0:HD], win_cache[P_MAX:WIN, 0:HD])
    pre = dict(t=t, sk=sk, wm=wm, ct=ct, st=st, wk=wk, kg=None, landed=None)
    if positions_km is None:
        return pre
    ntile = TOPK // P_MAX
    offs = _sb((P_MAX, ntile), nl.int32)
    ld(offs, positions_km[0:P_MAX, t, 0:ntile])
    pre.update(offs=offs, kg=_sb((P_MAX, ntile, HD), nl.bfloat16))
    return pre


def _gather_keys(pre, qr, comp_cache):
    """The row's selected keys, one indirect gather issued under the wq_b matmuls and kept clear of the chip collectives:
    it waits for a GpSimd copy that reads qr, so it comes after the front's all-gather; and a GpSimd memset waits for its
    data, on which the writes of the q all-gather's source wait (``pre["landed"]``)."""
    ntile = TOPK // P_MAX
    nc0 = comp_cache.shape[0] - 1
    offs, kg = pre["offs"], pre["kg"]
    bad = _sb((P_MAX, ntile))
    nisa.tensor_scalar(dst=bad, data=offs, op0=nl.less, operand0=0)
    offf = _sb((P_MAX, ntile))
    nisa.tensor_copy(dst=offf, src=offs)
    # a missing selection (-1) reads the null row Nc (all zeros)
    nisa.scalar_tensor_tensor(dst=offf, data=bad, op0=nl.multiply, operand0=float(nc0 + 1), op1=nl.add, operand1=offf)
    offu = _sb((P_MAX, ntile), nl.uint32)
    nisa.tensor_copy(dst=offu, src=offf)
    badb = _sb((P_MAX, ntile), nl.bfloat16)
    nisa.tensor_copy(dst=badb, src=bad)
    after_front = nisa.tensor_copy(dst=_sb((1, 1), nl.bfloat16), src=qr[0:1, 0:1], engine=nisa.engine.gpsimd)
    gk = nisa.dma_copy(
        dst=kg,
        src=comp_cache.ap(pattern=[[HD, TOPK], [1, HD]], offset=0, vector_offset=offu, indirect_dim=0),
    )
    gk.depends_on(after_front, kind=nisa.dependency.runtime)
    landed = nisa.memset(dst=_sb((1, 1)), value=0.0, engine=nisa.engine.gpsimd)
    landed.depends_on(gk, kind=nisa.dependency.runtime)
    pre.update(badb=badb, landed=landed)


def _attend(q, pre, lane: int, live: int, chip_group: ReplicaGroup, softmax_scale: float, xq_hook, xo_hook, q_done):
    """A row a lane. q [8 rows, 8 heads, 512] bf16 SBUF (this lane's heads, after RoPE) -> oT [128, 32, 8 rows] bf16 SBUF,
    the wo_a operand: this lane's heads of every row, after the inverse RoPE; rows >= live: 0.

    Two chip all-gathers from shared HBM to shared HBM, each between two core barriers. q: every rank's [live rows, 16
    heads, 512], of which lane t loads row t's 64 heads. o: every rank's two rows [2, 64 heads, 512], of which the lane
    loads its 8 heads of the live rows. No engine instruction reads the destination of a collective, only DMAs issued
    after the second barrier. Lanes >= live take part in both exchanges and compute nothing between them.

    q_done is called with this lane's last DMA of the q exchange."""
    prg = nl.program_id(0)
    assert live % 2 == 0 and 0 < live <= ROWS
    R64, KC4, W4 = 8 * NH_LANE, HD // P_MAX, NH_LANE * HD
    run = pre is not None
    has_comp = run and pre["kg"] is not None
    ntile = TOPK // P_MAX
    nk = WIN + (TOPK if has_comp else 0)
    qf = q.reshape((ROWS, W4))
    # ---- what the lane can do before the 64 heads of its row arrive: K^T of the window and of the gathered keys
    if run:
        wk, kg = pre["wk"], pre["kg"]
        wkt = _key_major_to_kt(wk, 2, WIN - P_MAX)
        if has_comp:
            kgt = _key_major_to_kt(kg, ntile)
            ones = _sb((P_MAX, R64), nl.bfloat16)
            nisa.memset(dst=ones, value=1.0)
            cnt_ps = nl.ndarray((R64, ntile), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=cnt_ps, stationary=ones, moving=pre["badb"])
            ninv = _sb((R64, 1))
            nisa.tensor_reduce(dst=ninv, op=nl.add, data=cnt_ps, axis=1, keepdims=True)
    # ---- q exchange
    nbq = live * 2 * W4 * 2
    qsh = nl.ndarray((live, 2, W4 * 2), dtype=nl.uint8, buffer=nl.shared_hbm, name=unique_name("attn_rl_qs"))
    qsv = qsh.view(nl.bfloat16)
    ws = [nisa.dma_copy(dst=qsv[0:live, prg, 0:W4], src=qf[0:live, 0:W4], **_DMA)]
    qrecv = _sb((live, W4), nl.bfloat16)  # the pair's halves: both programs write the full source
    nisa.sendrecv(src=qf[0:live, 0:W4], dst=qrecv, send_to_rank=1 - prg, recv_from_rank=1 - prg, pipe_id=_PIPE_RLQ)
    ws.append(nisa.dma_copy(dst=qsv[0:live, 1 - prg, 0:W4], src=qrecv, **_DMA))
    if has_comp:  # the collective follows these writes: it is issued after the key gather has landed
        for w_ in ws:
            w_.depends_on(pre["landed"], kind=nisa.dependency.runtime)
    nisa.core_barrier(data=qsh, cores=(0, 1))
    qg = nl.ndarray((4, nbq), dtype=nl.uint8, buffer=nl.shared_hbm, name=unique_name("attn_rl_qg"))
    ncc.all_gather(srcs=[qsh.reshape((1, nbq))], dsts=[qg], replica_group=chip_group, collective_dim=0)
    xq_hook()
    nisa.core_barrier(data=qg, cores=(0, 1))
    if run:
        t = pre["t"]
        q64 = _sb((R64, HD), nl.bfloat16)
        qgv = qg.view(nl.bfloat16).reshape((4 * live, 2 * NH_LANE, HD))
        for k in range(4):  # rank k's [program, head] block of row t: heads 16 k .. 16 k + 15
            ws.append(nisa.dma_copy(dst=q64[2 * NH_LANE * k:2 * NH_LANE * (k + 1), 0:HD], src=qgv[k * live + t], **_DMA))
        qps = nl.ndarray((P_MAX, KC4, R64), dtype=nl.bfloat16, buffer=nl.psum)
        for c in range(KC4):
            nisa.nc_transpose(dst=qps[0:P_MAX, c, 0:R64], data=q64[0:R64, c * P_MAX:(c + 1) * P_MAX])
        qt = _sb((P_MAX, KC4, R64), nl.bfloat16)
        nisa.tensor_copy(dst=qt, src=qps)
        s_ps = nl.ndarray((R64, WIN), dtype=nl.float32, buffer=nl.psum)
        for c in range(KC4):
            nisa.nc_matmul(dst=s_ps, stationary=qt[0:P_MAX, c, 0:R64], moving=wkt[0:P_MAX, c, 0:WIN], accumulate=(c > 0))
        s = _sb((R64, nk))
        nisa.scalar_tensor_tensor(dst=s[0:R64, 0:WIN], data=s_ps, op0=nl.multiply, operand0=softmax_scale, op1=nl.add,
                                  operand1=pre["wm"])
        if has_comp:
            c_ps = nl.ndarray((R64, TOPK), dtype=nl.float32, buffer=nl.psum)
            for c in range(KC4):
                nisa.nc_matmul(dst=c_ps, stationary=qt[0:P_MAX, c, 0:R64], moving=kgt[0:P_MAX, c, 0:TOPK],
                               accumulate=(c > 0))
            nisa.tensor_scalar(dst=s[0:R64, WIN:nk], data=c_ps, op0=nl.multiply, operand0=softmax_scale)
        # softmax with the sink; the null keys' exp(0) are taken out of the sum
        m = _sb((R64, 1))
        nisa.tensor_reduce(dst=m, op=nl.maximum, data=s, axis=1, keepdims=True)
        nisa.tensor_scalar(dst=m, data=m, op0=nl.maximum, operand0=-1e30)
        nm = _sb((R64, 1))
        nisa.tensor_scalar(dst=nm, data=m, op0=nl.multiply, operand0=-1.0)
        p = _sb((R64, nk))
        den = _sb((R64, 1))
        nisa.activation(dst=p, op=nl.exp, data=s, bias=nm, reduce_op=nl.add, reduce_res=den)
        es = _sb((R64, 1))
        nisa.activation(dst=es, op=nl.exp, data=pre["sk"], bias=nm)
        nisa.tensor_tensor(dst=den, data1=den, data2=es, op=nl.add)
        if has_comp:
            e0 = _sb((R64, 1))
            nisa.activation(dst=e0, op=nl.exp, data=nm)
            nisa.tensor_tensor(dst=e0, data1=e0, data2=ninv, op=nl.multiply)
            nisa.tensor_tensor(dst=den, data1=den, data2=e0, op=nl.subtract)
        nisa.reciprocal(dst=den, data=den)
        pb = _sb((R64, nk), nl.bfloat16)
        nisa.tensor_copy(dst=pb, src=p)
        tiles = [(0, P_MAX, wk, 0), (P_MAX, WIN - P_MAX, wk, 1)]
        if has_comp:
            tiles += [(WIN + i * P_MAX, P_MAX, kg, i) for i in range(ntile)]
        pt_ps = nl.ndarray((P_MAX, len(tiles), R64), dtype=nl.bfloat16, buffer=nl.psum)
        for i, (k0, kn, src, ti) in enumerate(tiles):
            nisa.nc_transpose(dst=pt_ps[0:kn, i, 0:R64], data=pb[0:R64, k0:k0 + kn])
        pt = _sb((P_MAX, len(tiles), R64), nl.bfloat16)
        nisa.tensor_copy(dst=pt[0:P_MAX, 0:1, 0:R64], src=pt_ps[0:P_MAX, 0:1, 0:R64])
        nisa.tensor_copy(dst=pt[0:WIN - P_MAX, 1:2, 0:R64], src=pt_ps[0:WIN - P_MAX, 1:2, 0:R64])
        if has_comp:
            nisa.tensor_copy(dst=pt[0:P_MAX, 2:len(tiles), 0:R64], src=pt_ps[0:P_MAX, 2:len(tiles), 0:R64])
        o_ps = nl.ndarray((R64, HD), dtype=nl.float32, buffer=nl.psum)
        for i, (k0, kn, src, ti) in enumerate(tiles):
            nisa.nc_matmul(dst=o_ps, stationary=pt[0:kn, i, 0:R64], moving=src[0:kn, ti, 0:HD], accumulate=(i > 0))
        o64 = _sb((R64, HD), nl.bfloat16)
        nisa.tensor_scalar(dst=o64, data=o_ps, op0=nl.multiply, operand0=den)
        fq.rope_tail(o64, pre["ct"], pre["st"], RD, inverse=True)
    q_done(ws[-1])
    # ---- o exchange: partition 8 t' + h of om = row t', this lane's head h
    nbo = 2 * R64 * HD * 2
    osh = nl.ndarray((2, R64, HD * 2), dtype=nl.uint8, buffer=nl.shared_hbm, name=unique_name("attn_rl_os"))
    if run:
        osv = osh.view(nl.bfloat16)
        nisa.dma_copy(dst=osv[prg], src=o64, **_DMA)
        orecv = _sb((R64, HD), nl.bfloat16)
        nisa.sendrecv(src=o64, dst=orecv, send_to_rank=1 - prg, recv_from_rank=1 - prg, pipe_id=_PIPE_RLO)
        nisa.dma_copy(dst=osv[1 - prg], src=orecv, **_DMA)
    nisa.core_barrier(data=osh, cores=(0, 1))
    og = nl.ndarray((4, nbo), dtype=nl.uint8, buffer=nl.shared_hbm, name=unique_name("attn_rl_og"))
    ncc.all_gather(srcs=[osh.reshape((1, nbo))], dsts=[og], replica_group=chip_group, collective_dim=0)
    xo_hook()
    nisa.core_barrier(data=og, cores=(0, 1))
    om = _sb((R64, HD), nl.bfloat16)
    if live < ROWS:  # whole tile: a 16-partition access cannot start at partition 48
        nisa.memset(dst=om, value=0.0)
    ogv = og.view(nl.bfloat16).reshape((ROWS, R64, HD))
    for t2 in range(live):
        nisa.dma_copy(dst=om[NH_LANE * t2:NH_LANE * (t2 + 1), 0:HD],
                      src=ogv[t2, NH_LANE * lane:NH_LANE * (lane + 1), 0:HD], **_DMA)
    tq = nl.ndarray((P_MAX, KC4, ROWS, NH_LANE), dtype=nl.bfloat16, buffer=nl.psum)
    for c in range(KC4):
        nisa.nc_transpose(dst=tq.reshape((P_MAX, KC4, R64))[0:P_MAX, c, 0:R64], data=om[0:R64, c * P_MAX:(c + 1) * P_MAX])
    oT = _sb((P_MAX, NH_LANE * KC4, ROWS), nl.bfloat16)  # oT[d, h * 4 + c, t] = tq[d, c, t, h]
    nisa.tensor_copy(dst=oT.reshape((P_MAX, NH_LANE * KC4 * ROWS)).ap(
        pattern=[[NH_LANE * KC4 * ROWS, P_MAX], [ROWS, KC4], [1, ROWS], [KC4 * ROWS, NH_LANE]], offset=0), src=tq)
    return oT


def _wo_a(oT, wa, scale):
    """lora [8, 1024] bf16 SBUF = o @ wo_a of this lane's heads."""
    lora = _sb((ROWS, OL), nl.bfloat16)
    for n in range(OL // 512):
        ps = nl.ndarray((ROWS, 512), dtype=nl.float32, buffer=nl.psum)
        for c in range(KA):
            nisa.nc_matmul(dst=ps, stationary=oT[0:P_MAX, c, 0:ROWS], moving=wa[0:P_MAX, c, n * 512:(n + 1) * 512],
                           accumulate=(c > 0))
        _evac(lora[0:ROWS, n * 512:(n + 1) * 512], ps, scale, slice(n * 512, (n + 1) * 512))
    return lora


def _transpose_lora(lora):
    ps = nl.ndarray((P_MAX, KB, ROWS), dtype=nl.bfloat16, buffer=nl.psum)
    for c in range(KB):
        nisa.nc_transpose(dst=ps[0:P_MAX, c, 0:ROWS], data=lora[0:ROWS, c * P_MAX:(c + 1) * P_MAX])
    lt = _sb((P_MAX, KB, ROWS), nl.bfloat16)
    nisa.tensor_copy(dst=lt, src=ps)
    return lt


def _wo_b(lt, wb, scale, out_rows, chip_group: ReplicaGroup, rs_hook):
    """out_rows [2, 5120] = this rank's rows of sum over the 8 lanes of lora @ wo_b."""
    prg = nl.program_id(0)
    part = _sb((ROWS, H))
    for n in range(H // 512):
        ps = nl.ndarray((ROWS, 512), dtype=nl.float32, buffer=nl.psum)
        for c in range(KB):
            nisa.nc_matmul(dst=ps, stationary=lt[0:P_MAX, c, 0:ROWS], moving=wb[0:P_MAX, c, n * 512:(n + 1) * 512],
                           accumulate=(c > 0))
        _evac(part[0:ROWS, n * 512:(n + 1) * 512], ps, scale, slice(n * 512, (n + 1) * 512))
    # sum over the 8 lanes: swap column halves with the peer program, then ReduceScatter rows over the chip
    half = H // 2
    mine = prg * half
    other = (1 - prg) * half
    recv = _sb((ROWS, half))
    send = _sb((ROWS, half))
    nisa.tensor_copy(dst=send, src=part[0:ROWS, other:other + half])
    nisa.sendrecv(src=send, dst=recv, send_to_rank=1 - prg, recv_from_rank=1 - prg, pipe_id=_PIPE_OUT)
    acc = _sb((ROWS, half))
    nisa.tensor_tensor(dst=acc, data1=part[0:ROWS, mine:mine + half], data2=recv, op=nl.add)
    red = _sb((T_SHARD, half))
    ncc.reduce_scatter(srcs=[acc], dsts=[red], op=nl.add, replica_group=chip_group, collective_dim=0)
    rs_hook()
    rb = _sb((T_SHARD, half), nl.bfloat16)
    nisa.tensor_copy(dst=rb, src=red)
    nisa.dma_copy(dst=out_rows[0:T_SHARD, mine:mine + half], src=rb, **_DMA)
    nisa.core_barrier(data=out_rows, cores=(0, 1))



def _fp8(w, n: int, k: int, scale, after):
    """This lane's FP8 weight tile [128, k, n] and its column scales, loaded after ``after``."""
    t = _sb((P_MAX, k, n), nl.float8_e4m3)
    nisa.dma_copy(dst=t, src=w, **_DMA).depends_on(after, kind=nisa.dependency.runtime)
    return t, _scale_rows(scale, n)


def target_core(
    qr: nl.NkiTensor,  # [8, 1280] bf16 SBUF (front)
    cos_q: nl.NkiTensor, sin_q: nl.NkiTensor,  # [8, 32] fp32 HBM: the rows' RoPE
    w: dict,  # wq_b [2, 128, 10, 4096], wo_a [2, 128, 32, 1024], wo_b [2, 128, 8, 5120] e4m3 HBM, *_s: column scales
    sinks: tuple,  # (gather_sinks(), layer)
    win_cache: nl.NkiTensor,  # [136, 512] bf16 HBM
    win_mask: nl.NkiTensor,  # [8, 136] fp32 HBM, additive
    comp_cache: nl.NkiTensor,  # [Nc + 1, 512] bf16 HBM, row Nc all zeros; None: a layer without compressed keys
    positions_km: nl.NkiTensor,  # [128, 8, 4] int32 HBM: the rows' 512 selected keys, key-major (-1 none), or None
    out_rows: nl.NkiTensor,  # [2, 5120] bf16 shared HBM (written)
    lane: int,
    live_rows: int,  # rows that attend; the others' output is 0
    chip_group: ReplicaGroup,
    softmax_scale: float,
    hooks: dict,  # independent work for the waits: "q" and "o" (the exchanges), "a" (wo_a), "rs" (reduce-scatter)
):
    """Attention of the target's rows, W8A16.

    The loads are ordered by dependencies, because all of them share the DMA rings: with wo_a and wo_b streaming, the
    small transfers of the q exchange took 25 us instead of 3. The wq_b tile first; after its first matmul group the
    RoPE rows, the row's small loads and wo_a; two groups later the key gather; wo_b after the q exchange."""
    prg = nl.program_id(0)
    cq = _sb((ROWS, RD // 2)); sq = _sb((ROWS, RD // 2))
    wq = _sb((P_MAX, QL // P_MAX, NH_LANE * HD), nl.float8_e4m3)
    nisa.dma_copy(dst=wq, src=w["wq_b"][prg], **_DMA)
    got = {}

    def loads(n, matmul):
        if n == 0:
            for dst, src in ((cq, cos_q), (sq, sin_q)):
                nisa.dma_copy(dst=dst, src=src, **_DMA).depends_on(matmul, kind=nisa.dependency.runtime)
            got["row"] = _row_loads(lane, live_rows, matmul, sinks, win_cache, win_mask, cos_q, sin_q, positions_km)
            got["after"] = matmul
        elif n == 2:
            if got["row"] is not None and got["row"]["kg"] is not None:
                _gather_keys(got["row"], qr, comp_cache)
            got["wo_a"] = _fp8(w["wo_a"][prg], OL, KA, w["wo_a_s"][prg], got["after"])

    q = _q_proj(qr, wq, w["wq_b_s"][prg], cq, sq, hook=loads)
    oT = _attend(q, got["row"], lane, live_rows, chip_group, softmax_scale, hooks["q"], hooks["o"],
                 q_done=lambda dma: got.update(q=dma))
    wb, scb = _fp8(w["wo_b"][prg], H, KB, w["wo_b_s"][prg], got["q"])
    hooks["a"]()
    lt = _transpose_lora(_wo_a(oT, *got["wo_a"]))
    _wo_b(lt, wb, scb, out_rows, chip_group, hooks["rs"])


def drafter_core(
    qr: nl.NkiTensor,  # [8, 1280] bf16 SBUF (front)
    cos_q: nl.NkiTensor, sin_q: nl.NkiTensor,  # [8, 32] fp32 HBM: the rows' RoPE
    w: dict,  # wq_b, wo_a, wo_b as for the target, bf16
    sinks: nl.NkiTensor,  # [2, 8] fp32 HBM (this rank's two lanes' heads)
    win_cache: nl.NkiTensor,  # [136, 512] bf16 HBM
    win_mask: nl.NkiTensor,  # [8, 136] fp32 HBM, additive
    out_rows: nl.NkiTensor,  # [2, 5120] bf16 shared HBM (written)
    chip_group: ReplicaGroup,
    softmax_scale: float,
    row_hook,  # emits independent work, once a row
    rs_hook,
):
    """Attention of the draft block's rows: window keys only, every lane its 8 heads of all rows, with the FP8 activation
    fake-quant of the reference."""
    prg = nl.program_id(0)
    cq = _sb((ROWS, RD // 2)); sq = _sb((ROWS, RD // 2))
    nisa.dma_copy(dst=cq, src=cos_q, **_DMA)
    nisa.dma_copy(dst=sq, src=sin_q, **_DMA)
    xq = fq.fq_fp8_block(qr, 32)
    wq = _sb((P_MAX, QL // P_MAX, NH_LANE * HD), nl.bfloat16)
    nisa.dma_copy(dst=wq, src=w["wq_b"][prg], **_DMA)
    q = _q_proj(xq, wq, None, cq, sq)
    NC = HD // P_MAX
    # qt[d, t, c, h] = q[t, h, c * 128 + d]
    qt = _sb((P_MAX, ROWS, NC, NH_LANE), nl.bfloat16)
    qps = nl.ndarray((P_MAX, NH_LANE, NC, ROWS), dtype=nl.bfloat16, buffer=nl.psum)
    for h in range(NH_LANE):
        for c in range(NC):
            nisa.nc_transpose(dst=qps[0:P_MAX, h, c, 0:ROWS], data=q[0:ROWS, h, c * P_MAX:(c + 1) * P_MAX])
    nisa.tensor_copy(dst=qt.reshape((P_MAX, ROWS * NC * NH_LANE)).ap(
        pattern=[[ROWS * NC * NH_LANE, P_MAX], [1, NH_LANE], [NH_LANE, NC], [NC * NH_LANE, ROWS]], offset=0), src=qps)
    sk = _sb((NH_LANE, 1))
    nisa.dma_copy(dst=sk, src=sinks[prg].reshape((NH_LANE, 1)), **_DMA)
    wk = _sb((P_MAX, 2, HD), nl.bfloat16)  # key-major: ring slots 0 .. 127, 128 .. 135
    nisa.dma_copy(dst=wk[0:P_MAX, 0, 0:HD], src=win_cache[0:P_MAX, 0:HD], **_DMA)
    nisa.dma_copy(dst=wk[0:WIN - P_MAX, 1, 0:HD], src=win_cache[P_MAX:WIN, 0:HD], **_DMA)
    wkt = _key_major_to_kt(wk, 2, WIN - P_MAX)
    wmr = _sb((NH_LANE, ROWS, WIN))
    nisa.dma_copy(dst=wmr, src=win_mask.ap(pattern=[[0, NH_LANE], [WIN, ROWS], [1, WIN]], offset=0), **_DMA)
    o_all = _sb((NH_LANE, ROWS, HD), nl.bfloat16)

    def score(t):
        s_ps = nl.ndarray((NH_LANE, WIN), dtype=nl.float32, buffer=nl.psum)
        for c in range(NC):
            nisa.nc_matmul(dst=s_ps, stationary=qt[0:P_MAX, t, c, 0:NH_LANE], moving=wkt[0:P_MAX, c, 0:WIN],
                           accumulate=(c > 0))
        s = _sb((NH_LANE, WIN))
        nisa.scalar_tensor_tensor(dst=s, data=s_ps, op0=nl.multiply, operand0=softmax_scale, op1=nl.add,
                                  operand1=wmr[0:NH_LANE, t, 0:WIN])
        return s

    def attend(t, s):
        # softmax with the sink: p = exp(s - m), den = sum p + exp(sink - m)
        m = _sb((NH_LANE, 1))
        nisa.tensor_reduce(dst=m, op=nl.maximum, data=s, axis=1, keepdims=True)
        nisa.tensor_scalar(dst=m, data=m, op0=nl.maximum, operand0=-1e30)
        nm = _sb((NH_LANE, 1))
        nisa.tensor_scalar(dst=nm, data=m, op0=nl.multiply, operand0=-1.0)
        p = _sb((NH_LANE, WIN))
        den = _sb((NH_LANE, 1))
        nisa.activation(dst=p, op=nl.exp, data=s, bias=nm, reduce_op=nl.add, reduce_res=den)
        es = _sb((NH_LANE, 1))
        nisa.activation(dst=es, op=nl.exp, data=sk, bias=nm)
        nisa.tensor_tensor(dst=den, data1=den, data2=es, op=nl.add)
        nisa.reciprocal(dst=den, data=den)
        pb = _sb((NH_LANE, WIN), nl.bfloat16)
        nisa.tensor_copy(dst=pb, src=p)
        tiles = ((0, P_MAX), (P_MAX, WIN - P_MAX))
        pt_ps = nl.ndarray((P_MAX, 2, NH_LANE), dtype=nl.bfloat16, buffer=nl.psum)
        pt = _sb((P_MAX, 2, NH_LANE), nl.bfloat16)
        for i, (k0, kn) in enumerate(tiles):
            nisa.nc_transpose(dst=pt_ps[0:kn, i, 0:NH_LANE], data=pb[0:NH_LANE, k0:k0 + kn])
        for i, (_, kn) in enumerate(tiles):
            nisa.tensor_copy(dst=pt[0:kn, i:i + 1, 0:NH_LANE], src=pt_ps[0:kn, i:i + 1, 0:NH_LANE])
        o_ps = nl.ndarray((NH_LANE, HD), dtype=nl.float32, buffer=nl.psum)
        for i, (_, kn) in enumerate(tiles):
            nisa.nc_matmul(dst=o_ps, stationary=pt[0:kn, i, 0:NH_LANE], moving=wk[0:kn, i, 0:HD], accumulate=(i > 0))
        nisa.tensor_scalar(dst=o_all[0:NH_LANE, t, 0:HD], data=o_ps, op0=nl.multiply, operand0=den)
        row_hook()

    # row t + 1's scores are emitted before row t's softmax, so the PE works while Vector and Scalar run the softmax
    cur = score(0)
    for t in range(ROWS):
        nxt = score(t + 1) if t + 1 < ROWS else None
        attend(t, cur)
        cur = nxt
    ct = _sb((NH_LANE, ROWS, RD // 2)); st = _sb((NH_LANE, ROWS, RD // 2))
    nisa.dma_copy(dst=ct, src=cos_q.ap(pattern=[[0, NH_LANE], [RD // 2, ROWS], [1, RD // 2]], offset=0), **_DMA)
    nisa.dma_copy(dst=st, src=sin_q.ap(pattern=[[0, NH_LANE], [RD // 2, ROWS], [1, RD // 2]], offset=0), **_DMA)
    fq.rope_tail(o_all, ct, st, RD, inverse=True)
    oq = fq.fq_fp8_block_wide(o_all.reshape((NH_LANE, ROWS * HD)), P_MAX, 32).reshape((NH_LANE, ROWS, HD))
    # oT[d, h * 4 + c, t] = o[h, t, c * 128 + d]
    tq = nl.ndarray((P_MAX, ROWS, NC, NH_LANE), dtype=nl.bfloat16, buffer=nl.psum)
    for t in range(ROWS):
        for c in range(NC):
            nisa.nc_transpose(dst=tq[0:P_MAX, t, c, 0:NH_LANE], data=oq[0:NH_LANE, t, c * P_MAX:(c + 1) * P_MAX])
    oT = _sb((P_MAX, KA, ROWS), nl.bfloat16)
    nisa.tensor_copy(dst=oT.reshape((P_MAX, KA * ROWS)).ap(
        pattern=[[KA * ROWS, P_MAX], [1, ROWS], [ROWS, NC], [NC * ROWS, NH_LANE]], offset=0), src=tq)
    wa = _sb((P_MAX, KA, OL), nl.bfloat16)
    nisa.dma_copy(dst=wa, src=w["wo_a"][prg], **_DMA)
    lt = _transpose_lora(fq.fq_fp8_block(_wo_a(oT, wa, None), 32))
    wb = _sb((P_MAX, KB, H), nl.bfloat16)
    nisa.dma_copy(dst=wb, src=w["wo_b"][prg], **_DMA)
    _wo_b(lt, wb, None, out_rows, chip_group, rs_hook)

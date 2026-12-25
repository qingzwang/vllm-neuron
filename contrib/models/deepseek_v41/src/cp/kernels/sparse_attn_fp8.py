# SPDX-License-Identifier: Apache-2.0
"""The prefill's sparse attention on FP8 records of the compressed KV.

As pf/kernels/sparse_attn.py, but the 512 selected rows of a query are gathered as records of 576 bytes instead of bf16 rows
of 1024. A record has a scale for 16 of its 512 values, so codes times scales -> bf16 (exact) comes right after the gather
and before the matmuls. The records of the next queries are loaded during the multiplication of the current ones. The window
rows are bf16."""

import nki
import nki.isa as nisa
import nki.language as nl

from deepseek_v41_neuron.pf.kernels.lnc import sync_inputs
from deepseek_v41_neuron.pf.kernels.sparse_attn import (_D, _GROUP, _K, _LNC, _LOOKAHEAD, _MASK, _MAX_FLOOR, _NBUF, _NKT,  # noqa: F401
                                         _NLB, _P, _SUBS, _SUM_FLOOR, SAFE_BARRIERS, _epilogue, _rope_rows, _sbt,
                                         gather_offsets)

CREC = 288  # comp record, 16-bit words (256 code words + 32 bf16 scales)
DEQ_ENGINE = {"vector": nisa.vector_engine, "gpsimd": nisa.gpsimd_engine}["vector"]


def _body_rec(q, win, crec, sel, goff, sinks, softmax_scale, cosr=None, sinr=None):
    # q [R, 64, 512] (rows layout) or [4, R, 16, 512] ("split4": head group s of query r at (s, r); the TP
    # all-to-all's natural layout, so neither side needs an XLA transpose). The output has q's layout.
    sync_inputs(q, win, crec, sel, goff, sinks, cosr, sinr)
    assert crec.shape[1] == CREC and crec.dtype == nl.bfloat16, (crec.shape, crec.dtype)
    split4 = len(q.shape) == 4
    if split4:
        ng, query_count, hg, d = q.shape
        ht = ng * hg
    else:
        query_count, ht, d = q.shape
    assert ht == 64 and d == _D
    assert nl.num_programs(axes=0) == _LNC
    assert query_count % (_LNC * _GROUP) == 0
    slot = ht
    g_size = _GROUP
    qpp = query_count // _LNC
    pb_size = qpp if qpp < _P else _P
    assert qpp % pb_size == 0
    n_pb = qpp // pb_size
    n_groups = qpp // g_size
    n_gl = pb_size // g_size
    rows = g_size * ht
    sm_rows = g_size * slot
    n_buf = _NBUF

    pid = nl.program_id(0)
    q_base = pid * qpp
    output = nl.ndarray(q.shape, dtype=nl.bfloat16, buffer=nl.shared_hbm, name="sparse_attn8_output")

    def _q_dma(sb, t, q0, nq, load):
        """rows (j, h) of nq consecutive queries from q0 (h = s * hg + hl) between SBUF sb [nq * ht, D] and t (either
        layout); split4: one DMA per (query, head group) of hg rows (a DMA's outer dim must map partitions)."""
        if not split4:
            ap = t.ap(pattern=[[_D, nq * ht], [1, _D]], offset=q0 * ht * _D)
            if load:
                nisa.dma_copy(dst=sb, src=ap)
            else:
                nisa.dma_copy(dst=ap, src=sb)
            return
        for j in range(nq):
            for sgi in range(ng):
                r0 = j * ht + sgi * hg
                ap = t.ap(pattern=[[_D, hg], [1, _D]], offset=((sgi * query_count + q0 + j) * hg) * _D)
                if load:
                    nisa.dma_copy(dst=sb[r0:r0 + hg, 0:_D], src=ap)
                else:
                    nisa.dma_copy(dst=ap, src=sb[r0:r0 + hg, 0:_D])

    def _cs_rows(qg):
        """fp32 [2 * Ht, 32] cos / sin: each query's Ht head rows take its position's table row (broadcast DMA)."""
        cs = _sbt((sm_rows, 32))
        sn = _sbt((sm_rows, 32))
        for j in range(g_size):
            nisa.dma_copy(dst=cs[j * ht:(j + 1) * ht, 0:32], src=cosr.ap(pattern=[[0, ht], [1, 32]], offset=(qg + j) * 32),
                          dge_mode=nisa.dge_mode.none)
            nisa.dma_copy(dst=sn[j * ht:(j + 1) * ht, 0:32], src=sinr.ap(pattern=[[0, ht], [1, 32]], offset=(qg + j) * 32),
                          dge_mode=nisa.dge_mode.none)
        return cs, sn

    sink_col = nl.ndarray((sm_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sink_col, src=sinks.ap(pattern=[[1, sm_rows], [1, 1]], offset=0))

    # group selector: gsel[p, gl, c] = 1 when p == gl * G + c // slot (adds query p's bias row to its Ht rows)
    gsel = nl.ndarray((_P, n_gl, sm_rows), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=gsel, value=0.0)
    gsel_iota = nl.ndarray((_P, n_gl, g_size, ht), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=gsel_iota, pattern=[[-g_size, n_gl], [-1, g_size], [0, ht]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=gsel.reshape_dim(2, (g_size, slot))[0:_P, 0:n_gl, 0:g_size, 0:ht], data=gsel_iota,
                       op0=nl.equal, operand0=0.0)

    qpad = []
    for _par in range(2):
        qrow = []
        for _j in range(g_size):
            tq = nl.ndarray((_P, _NLB, sm_rows), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.memset(dst=tq, value=0.0)
            qrow.append(tq)
        qpad.append(qrow)

    # ---- per position block: bias [pb, K] and gather offsets [128, pb, 5] (uint32)
    bias_blocks = []
    index_blocks = []
    for pb in range(n_pb):
        q0 = q_base + pb * pb_size
        sel_i = nl.ndarray((pb_size, _K), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sel_i, src=sel.ap(pattern=[[_K, pb_size], [1, _K]], offset=q0 * _K))
        valid = nl.ndarray((pb_size, _K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=valid, data=sel_i, op0=nl.greater_equal, operand0=0.0)
        bias = nl.ndarray((pb_size, _K), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=bias, data=valid, op0=nl.add, operand0=-1.0, op1=nl.multiply, operand1=-_MASK)
        bias_blocks.append(bias)
        gi = nl.ndarray((_P, pb_size, _NKT), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=gi, src=goff.ap(pattern=[[_NKT, _P], [_P * _NKT, pb_size], [1, _NKT]],
                                          offset=q0 * _P * _NKT))
        index = nl.ndarray((_P, pb_size, _NKT), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=index, src=gi)
        index_blocks.append(index)

    # ---- gathers
    gath = []
    for _b in range(n_buf):
        tb = nl.ndarray((_P, _NKT * _D), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.memset(dst=tb, value=0.0)
        gath.append(tb)
    # raw comp records of a query's 512 rows ([128, 4 tiles x 288 words]; DMA'd ahead into their own buffers, so the
    # gather of the next queries overlaps the dequant multiply of the current group)
    recb = []
    for _b in range(n_buf):
        rb = nl.ndarray((_P, 4 * CREC), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.memset(dst=rb, value=0.0)  # skipped (OOB) slots keep finite bytes: 0 / an earlier valid record
        recb.append(rb)
    issued = [False] * qpp
    dequant = [False] * qpp

    def ensure_dequant(upto):
        """gath comp part of queries < upto = codes x per-16 scales (exact in bf16: e2m1 x e4m3fn values)."""
        for n in range(upto if upto < qpp else qpp):
            if not dequant[n]:
                dequant[n] = True
                rb, nb = recb[n % n_buf], gath[n % n_buf]
                c8 = rb.view(nl.float8_e4m3)  # [128, 4 x 576] bytes
                for t in range(4):
                    nisa.tensor_tensor(
                        dst=nb[0:_P, (1 + t) * _D:(2 + t) * _D].reshape((_P, 32, 16)),
                        data1=c8[0:_P, 2 * CREC * t:2 * CREC * t + _D].reshape((_P, 32, 16)),
                        data2=rb[0:_P, CREC * t + _D // 2:CREC * (t + 1)].reshape((_P, 32, 1)).broadcast(2, 16),
                        op=nl.multiply, engine=DEQ_ENGINE)

    def ensure_gather(upto):
        for n in range(upto if upto < qpp else qpp):
            if not issued[n]:
                issued[n] = True
                idx = index_blocks[n // pb_size]
                nb = gath[n % n_buf]
                nisa.dma_copy(dst=nb[0:_P, 0:_D],
                              src=win.ap(pattern=[[_D, _P], [1, _D]], offset=0,
                                         vector_offset=idx[0:_P, n % pb_size, 0:1], indirect_dim=0),
                              oob_mode=nisa.oob_mode.skip)
                nisa.dma_copy(dst=recb[n % n_buf][0:_P, 0:4 * CREC],
                              src=crec.ap(pattern=[[CREC, _P * 4], [1, CREC]], offset=0,
                                          vector_offset=idx[0:_P, n % pb_size, 1:_NKT], indirect_dim=0),
                              oob_mode=nisa.oob_mode.skip)

    ensure_gather(_LOOKAHEAD)
    state = {}

    def stage_a_prologue(g):
        qg = q_base + g * g_size
        par = g % 2
        ensure_gather((g + 1) * g_size + _LOOKAHEAD)
        ensure_dequant((g + 1) * g_size)  # this group's records (gathered one group ahead)
        qa_sb = nl.ndarray((rows, _D), dtype=nl.bfloat16, buffer=nl.sbuf)
        _q_dma(qa_sb, q, qg, g_size, True)
        if cosr is not None:
            cs, sn = _cs_rows(qg)
            _rope_rows(qa_sb, cs, sn, rows, False)
        qt_ps = nl.ndarray((_P, _NLB, rows), dtype=nl.bfloat16, buffer=nl.psum)
        for blk in range(_NLB):
            nisa.nc_transpose(dst=qt_ps[0:_P, blk, 0:rows], data=qa_sb[0:rows, blk * _P:(blk + 1) * _P])
        for j in range(g_size):
            c0 = j * slot
            nisa.tensor_copy(dst=qpad[par][j][0:_P, 0:_NLB, c0:c0 + ht], src=qt_ps[0:_P, 0:_NLB, j * ht:(j + 1) * ht],
                             engine=nisa.engine.vector)
        # fp32 scores (the GLM kernel rounds them to bf16; with 512-dim heads that moves logits by ~0.05)
        state[g] = {"lat": nl.ndarray((sm_rows, _K), dtype=nl.float32, buffer=nl.sbuf)}

    def key_block(gq, t0, nt, blk):
        ps = nl.ndarray((_P, nt * _P), dtype=nl.bfloat16, buffer=nl.psum)
        for tl in range(nt):
            col = (t0 + tl) * _D + blk * _P
            nisa.nc_transpose(dst=ps[0:_P, tl * _P:(tl + 1) * _P], data=gq[0:_P, col:col + _P])
        sb = nl.ndarray((_P, nt * _P), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=sb, src=ps, engine=nisa.engine.scalar if blk % 2 else nisa.engine.vector)
        return sb

    def stage_a_tile(g, s):
        t0, nt = _SUBS[s]
        w = nt * _P
        k0 = t0 * _P
        par = g % 2
        gl = g % n_gl
        pb = (g * g_size) // pb_size
        st = state[g]
        lat_ps = nl.ndarray((sm_rows, w), dtype=nl.float32, buffer=nl.psum)
        for j in range(g_size):
            gq = gath[(g * g_size + j) % n_buf]
            for blk in range(_NLB):
                kt = key_block(gq, t0, nt, blk)
                nisa.nc_matmul(dst=lat_ps, stationary=qpad[par][j][0:_P, blk, 0:sm_rows], moving=kt,
                               accumulate=(j > 0 or blk > 0))
        nisa.nc_matmul(dst=lat_ps, stationary=gsel[0:pb_size, gl, 0:sm_rows],
                       moving=bias_blocks[pb][0:pb_size, k0:k0 + w], accumulate=True)
        nisa.activation(dst=st["lat"][0:sm_rows, k0:k0 + w], op=nl.copy, data=lat_ps)

    def stage_s(g, step):
        st = state[g]
        if step == 0:
            st["scores"] = nl.ndarray((sm_rows, _K), dtype=nl.float32, buffer=nl.sbuf)
            st["row_max"] = nl.ndarray((sm_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar_reduce(dst=st["scores"], data=st["lat"], op0=nl.multiply, operand0=softmax_scale,
                                      reduce_op=nl.maximum, reduce_res=st["row_max"])
            nisa.tensor_tensor(dst=st["row_max"], data1=st["row_max"], data2=sink_col, op=nl.maximum)
        elif step == 1:
            neg_max = nl.ndarray((sm_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=neg_max, data=st["row_max"], op0=nl.maximum, operand0=_MAX_FLOOR,
                               op1=nl.multiply, operand1=-1.0)
            st["row_sum"] = nl.ndarray((sm_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=st["scores"], op=nl.exp, data=st["scores"], bias=neg_max, reduce_op=nl.add,
                            reduce_res=st["row_sum"], reduce_cmd=nisa.reduce_cmd.reset_reduce)
            sink_e = nl.ndarray((sm_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=sink_e, op=nl.exp, data=sink_col, bias=neg_max)
            nisa.tensor_tensor(dst=st["row_sum"], data1=st["row_sum"], data2=sink_e, op=nl.add)
        elif step == 2:
            nisa.tensor_scalar(dst=st["row_sum"], data=st["row_sum"], op0=nl.maximum, operand0=_SUM_FLOOR)
            recip = nl.ndarray((sm_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=recip, data=st["row_sum"])
            st["prob"] = nl.ndarray((sm_rows, _K), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=st["prob"], data=st["scores"], op0=nl.multiply, operand0=recip)
        else:
            st["pt"] = nl.ndarray((_P, _NKT, sm_rows), dtype=nl.bfloat16, buffer=nl.sbuf)
            for c0, cn in ((0, 4), (4, 1)):
                pt_ps = nl.ndarray((_P, cn, sm_rows), dtype=nl.bfloat16, buffer=nl.psum)
                for i in range(cn):
                    tt = c0 + i
                    nisa.nc_transpose(dst=pt_ps[0:_P, i, 0:sm_rows], data=st["prob"][0:sm_rows, tt * _P:(tt + 1) * _P])
                nisa.tensor_copy(dst=st["pt"][0:_P, c0:c0 + cn, 0:sm_rows], src=pt_ps, engine=nisa.engine.vector)

    def stage_b(g):
        st = state[g]
        out_ps = nl.ndarray((sm_rows, _D), dtype=nl.float32, buffer=nl.psum)
        for tt in range(_NKT):
            for j in range(g_size):
                gq = gath[(g * g_size + j) % n_buf]
                r0 = j * slot
                nisa.nc_matmul(dst=out_ps[r0:r0 + ht, 0:_D], stationary=st["pt"][0:_P, tt, r0:r0 + ht],
                               moving=gq[0:_P, tt * _D:(tt + 1) * _D], accumulate=(tt > 0),
                               tile_position=(0, r0), tile_size=(_P, slot))
        out_sb = nl.ndarray((sm_rows, _D), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.activation(dst=out_sb, op=nl.copy, data=out_ps)
        if cosr is not None:
            cs, sn = _cs_rows(q_base + g * g_size)
            _epilogue(out_sb, cs, sn, sm_rows)
        _q_dma(out_sb, output, q_base + g * g_size, g_size, False)
        del state[g]

    # softmax steps spread over the two QK sub-tiles of the next group
    s_steps = ((0, 1), (2, 3))
    for g in range(n_groups + 1):
        if g < n_groups:
            stage_a_prologue(g)
        for s in range(len(_SUBS)):
            if g < n_groups:
                stage_a_tile(g, s)
            if g > 0:
                for step in s_steps[s]:
                    stage_s(g - 1, step)
        if g > 0:
            stage_b(g - 1)
    nisa.core_barrier(output, (0, 1))  # LNC2 consumers may split rows differently from the programs
    return output


@nki.jit
def sparse_attn_prefill_rec_epi(q, win, crec, sel, goff, sinks, cosr, sinr, softmax_scale):
    """sparse_attn_prefill_rec with the query RoPE in the prologue and the inverse RoPE + act_quant of the output in the
    epilogue (cosr / sinr fp32 [R, 32]; q un-rotated), as sparse_attn_prefill_epi."""
    return _body_rec(q, win, crec, sel, goff, sinks, softmax_scale, cosr, sinr)



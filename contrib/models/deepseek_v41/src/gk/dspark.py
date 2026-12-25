# SPDX-License-Identifier: Apache-2.0
"""The DSpark drafter: 3 draft layers and a Markov head, one program after the target's.

  main_x = main_norm(main_proj(act_quant(the target's inputs to the attention of layers 37, 38, 39)))       [8 rows, H]
  for each draft layer j:  window_j[position % 128] <- fp8(rope(kv_norm(wkv_j(main_x))))                     kept rows only
  x = embedding(block), block = [newest token, 4 noise tokens, 3 rows of padding]
  3 times: attention over the window and the whole block, MoE with 128 experts of which 3 are taken, mHC
  logits = head(norm(x));  for i in 0 .. 4:  token[i + 1] = argmax(logits[i] + markov(token[i]))

The host gives the ring slot of every row (dwin_slot: out of bounds for a row that was not kept; bwin_slot: block row t is at
slot 128 + t), the mask of the window and the rotary tables."""

import nki.isa as nisa
import nki.language as nl
import nki.collectives as ncc
from nki.collectives import ReplicaGroup

from . import attn_front, attn_layer, fq, mhc, rows_device
from .head_sample import dsv41_head_tail
from .lanes import load_rows, publish_rows
from .moe import dsv41_moe_decode_layer
from .nk import gather_head_rows, load_lane_residual_lnc2, reset_trace_names, unique_name

P_MAX = 128
H = 5120
HC = 4
ROWS = 8
T_SHARD = 2
LANES = 8
NBLK = 5
MR = 256  # markov rank
V_S = 2020
NSLOT = 16
_DMA = {"dge_mode": nisa.dge_mode.none}
_PIPE_A = 12
_PIPE_MP = 25
# The Markov chain's (max, id) pairs of the 64 ranks are gathered through shared HBM (the MoE's LNC2 form), not by an
# SBUF all-gather: on Neuron SDK 2.34 the engine reads that follow a 64-rank SBUF all-gather which is not the last
# collective of its block can run before the gather has written the whole tile: on a fixed set of ranks the entries of
# the sources that arrive last still held the tile's previous content, and the arg-max returned the 1e9 "no candidate"
# value for some slots (the ranks' drafts disagreed; SDK 2.33 did not show it)


def _sb(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def main_x_rows(main_hidden, main_proj, main_norm_w, chip_group, eps):
    """main_hidden [3, 2, H] bf16 HBM, main_proj [2, 128, 120, 640] bf16 (lane slices, k = c*128 + p over the
    concatenated 15360), main_norm_w [H] fp32 -> this rank's main_x rows [2, H] bf16 in shared HBM (both halves)."""
    prg = nl.program_id(0)
    K = 3 * H
    KC = K // P_MAX
    NLc = H // LANES  # 640
    own = _sb((T_SHARD, K), nl.bfloat16)
    for j in range(3):
        nisa.dma_copy(dst=own[0:T_SHARD, j * H:(j + 1) * H], src=main_hidden[j], **_DMA)
    oq = fq.fq_fp8_block(own, 32)
    allr = _sb((ROWS, K), nl.bfloat16)
    ncc.all_gather(srcs=[oq], dsts=[allr], replica_group=chip_group, collective_dim=0)
    pst = nl.ndarray((P_MAX, KC, ROWS), dtype=nl.bfloat16, buffer=nl.psum)
    for c in range(KC):
        nisa.nc_transpose(dst=pst[0:P_MAX, c, 0:ROWS], data=allr[0:ROWS, c * P_MAX:(c + 1) * P_MAX])
    xt = _sb((P_MAX, KC, ROWS), nl.bfloat16)
    nisa.tensor_copy(dst=xt, src=pst)
    lane = _sb((ROWS, NLc))
    # perf: streamed in contraction chunks (all 640 columns each), 512 + 128-column matmuls accumulating in PSUM in the
    # same c order as before (bit-identical), 240 matmuls instead of 600
    KCH = 24
    ps0 = nl.ndarray((ROWS, 512), dtype=nl.float32, buffer=nl.psum)
    ps1 = nl.ndarray((ROWS, NLc - 512), dtype=nl.float32, buffer=nl.psum)
    for k0 in range(0, KC, KCH):
        w = _sb((P_MAX, KCH, NLc), nl.bfloat16)
        nisa.dma_copy(dst=w, src=main_proj[prg, 0:P_MAX, k0:k0 + KCH, 0:NLc], **_DMA)
        for c in range(k0, k0 + KCH):
            nisa.nc_matmul(dst=ps0, stationary=xt[0:P_MAX, c, 0:ROWS], moving=w[0:P_MAX, c - k0, 0:512],
                           accumulate=(c > 0))
            nisa.nc_matmul(dst=ps1, stationary=xt[0:P_MAX, c, 0:ROWS], moving=w[0:P_MAX, c - k0, 512:NLc],
                           accumulate=(c > 0))
    nisa.tensor_copy(dst=lane[0:ROWS, 0:512], src=ps0)
    nisa.tensor_copy(dst=lane[0:ROWS, 512:NLc], src=ps1)
    pair = _sb((ROWS, 2, NLc))
    nisa.tensor_copy(dst=pair[0:ROWS, prg, 0:NLc], src=lane)
    nisa.sendrecv(src=lane, dst=pair[0:ROWS, 1 - prg, 0:NLc], send_to_rank=1 - prg, recv_from_rank=1 - prg,
                  pipe_id=_PIPE_MP)
    full = _sb((ROWS, 4, 2, NLc))
    ncc.all_gather(srcs=[pair.reshape((ROWS, 2 * NLc))], dsts=[full.reshape((ROWS, 8 * NLc))],
                   replica_group=chip_group, collective_dim=1)
    mp = _sb((ROWS, H), nl.bfloat16)  # the FP8 Linear's bf16 output
    nisa.tensor_copy(dst=mp, src=full.reshape((ROWS, H)))
    mx = fq.rmsnorm_rows(mp, fq.load_row_bcast(main_norm_w, ROWS, H), eps)
    rows = nl.ndarray((ROWS, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=unique_name("dspark_main_x"))
    if prg == 0:
        nisa.dma_copy(dst=rows, src=mx)
    nisa.core_barrier(data=rows, cores=(0, 1))
    return rows


def _argmax_global(l: nl.NkiTensor, vocab_base_f: nl.NkiTensor, vocab_group: ReplicaGroup):
    """l [16, V_S] fp32 SBUF (this rank's vocab shard) -> global argmax token ids [16, 1] fp32 SBUF (same on all
    ranks; ties -> smallest id)."""
    R = l.shape[0]
    mx8 = _sb((R, 8))
    nisa.max8(dst=mx8, src=l)
    ix8 = _sb((R, 8), nl.uint32)
    nisa.nc_find_index8(dst=ix8, data=l, vals=mx8)
    pair = _sb((R, 2))
    nisa.tensor_copy(dst=pair[0:R, 0:1], src=mx8[0:R, 0:1])
    ixf = _sb((R, 1))
    nisa.tensor_copy(dst=ixf, src=ix8[0:R, 0:1])
    nisa.tensor_scalar(dst=ixf, data=ixf, op0=nl.minimum, operand0=float(V_S - 1))
    nisa.tensor_tensor(dst=pair[0:R, 1:2], data1=ixf, data2=vocab_base_f, op=nl.add)
    allp = _sb((R, 64, 2))
    # both programs hold the same pair and write the same bytes; uint8-typed exchange buffers (an HBM all-gather
    # of 32-bit words is not bit-exact, indexer._gather_lane_candidates_hbm); rank-major in HBM, slot-major in SBUF
    own = nl.ndarray((R, 8), dtype=nl.uint8, buffer=nl.shared_hbm, name=unique_name("dspark_am_pair"))
    nisa.dma_copy(dst=own.view(nl.float32), src=pair)
    nisa.core_barrier(data=own, cores=(0, 1))
    allh = nl.ndarray((64, R, 8), dtype=nl.uint8, buffer=nl.shared_hbm, name=unique_name("dspark_am_all"))
    ncc.all_gather(srcs=[own.reshape((1, R * 8))], dsts=[allh.reshape((64, R * 8))], replica_group=vocab_group,
                   collective_dim=0)
    nisa.core_barrier(data=allh, cores=(0, 1))
    nisa.dma_copy(dst=allp, src=allh.view(nl.float32).ap(pattern=[[2, R], [2 * R, 64], [1, 2]], offset=0))
    vals = _sb((R, 64))
    ids = _sb((R, 64))
    nisa.tensor_copy(dst=vals, src=allp[0:R, 0:64, 0])
    nisa.tensor_copy(dst=ids, src=allp[0:R, 0:64, 1])
    gmax = _sb((R, 1))
    nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=vals, axis=1, keepdims=True)
    # candidates: id where value == gmax else +BIG; take the min id
    eq = _sb((R, 64))
    nisa.tensor_scalar(dst=eq, data=vals, op0=nl.equal, operand0=gmax)
    cand = _sb((R, 64))
    # cand = id * eq + (1 - eq) * 1e9
    nisa.tensor_tensor(dst=cand, data1=ids, data2=eq, op=nl.multiply)
    pen = _sb((R, 64))
    nisa.tensor_scalar(dst=pen, data=eq, op0=nl.multiply, operand0=-1e9, op1=nl.add, operand1=1e9)
    nisa.tensor_tensor(dst=cand, data1=cand, data2=pen, op=nl.add)
    tok = _sb((R, 1))
    nisa.tensor_reduce(dst=tok, op=nl.minimum, data=cand, axis=1, keepdims=True)
    return tok


def dsv41_dspark_kernel(
    # ---- the step (host)
    dwin_slot, bwin_slot, bwin_mask, cos_m, sin_m, cos_b, sin_b,
    row_host_ids, row_tidx,  # the draft block's tokens: host ids, or indices into the target's tokens
    # ---- the target's outputs of this step
    main_hidden, target_tokens,
    # ---- attention and mixer weights of the 3 draft layers (weights.py)
    d_attn_norm, d_w1, d_q_norm, d_kv_norm, d_wq_b, d_sinks, d_wo_a, d_wo_b, d_hc_attn_fn, d_hc_attn_aff,
    d_hc_ffn_fn, d_hc_ffn_aff, main_proj, main_norm_w, d_norm_w, markov_embed, markov_head_t, lm_head_t, vocab_base,
    embed_shard,
    # ---- MoE weights: 128 experts, 2 a rank
    gamma_all, router_w_all, router_b_all, rgu_w_all, rgu_s_all, rd_w_all, rd_s_all, sgu_w_all, sgu_s_all, sd_w_all,
    sd_s_all, rank_id, shared_rank_id,
    # ---- written in place: window caches [3, 136, 512], drafts [16, 5] fp32
    dwin_cache, io_drafts,
    chip_group: ReplicaGroup, ep_group: ReplicaGroup, tp_group: ReplicaGroup, vocab_group: ReplicaGroup,
    q_in_chip: int, eps: float, hc_eps: float, sinkhorn_iters: int, ep_size: int, tp_size: int, top_k: int,
    routed_scaling_factor: float, swiglu_limit: float, vocab_size: int,
):
    """The DSpark drafter: the target's kept rows enter the drafter's window, then a block of 5 draft positions runs
    through 3 layers and a Markov chain turns its logits into tokens. Returns (drafts, window caches)."""
    reset_trace_names()
    prg = nl.program_id(0)
    ids = rows_device.token_row_ids(rows_device.host_row_ids(row_host_ids), row_tidx, target_tokens)
    x_shard = rows_device.embed_own_rows(ids, embed_shard, vocab_base, ep_group)
    tok = rows_device.slot_first(ids)
    # ---- 1. the kept rows' hidden states -> window KV of each draft layer
    mx_rows = main_x_rows(main_hidden, main_proj, main_norm_w, chip_group, eps)
    own_mx = mx_rows[2 * q_in_chip:2 * q_in_chip + 2]
    for j in range(3):
        attn_front.attn_front(own_mx, None, d_w1[j], None, d_q_norm[j], d_kv_norm[j], cos_m, sin_m, dwin_slot,
                              dwin_cache[j], chip_group, 0, False, False, eps, act_quant=True)
    # ---- 2. the draft block
    tiles = [load_lane_residual_lnc2(x_shard, _PIPE_A)] * HC
    pre_prev = _sb((P_MAX, T_SHARD, HC))
    nisa.memset(dst=pre_prev, value=0.0)
    nisa.memset(dst=pre_prev[0:P_MAX, 0:T_SHARD, 0:1], value=1.0)
    e4m3 = nl.float8_e4m3
    for j in range(3):
        mixer = mhc.load_mixer_weights(d_hc_attn_fn[j], d_hc_attn_aff[j], HC, H // P_MAX)
        sf = mhc.streams_fp32(tiles)
        background = mhc.Background(mhc.mixer_gen(sf, mixer, eps, hc_eps, sinkhorn_iters))
        x_rows = publish_rows(mhc.combine(sf, pre_prev, nl.bfloat16), f"dspark_attn_in_{j}")
        nisa.core_barrier(data=x_rows, cores=(0, 1))
        w = dict(attn_norm=d_attn_norm[j], w1=d_w1[j], q_norm=d_q_norm[j], kv_norm=d_kv_norm[j], wq_b=d_wq_b[j],
                 sinks=d_sinks[j], wo_a=d_wo_a[j], wo_b=d_wo_b[j])
        out_rows = nl.ndarray((T_SHARD, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=unique_name(f"dsp_ao{j}"))
        attn_layer.drafter_layer(x_rows, w, dwin_cache[j],
                                 dict(cos_q=cos_b, sin_q=sin_b, win_slot=bwin_slot, win_mask=bwin_mask), out_rows,
                                 chip_group, eps, background.step, background.finish)
        pre, post, comb = background.finish()
        tiles = mhc.post(sf, post, comb, load_rows(out_rows))
        mixer = mhc.load_mixer_weights(d_hc_ffn_fn[j], d_hc_ffn_aff[j], HC, H // P_MAX)
        sf = mhc.streams_fp32(tiles)
        background = mhc.Background(mhc.mixer_gen(sf, mixer, eps, hc_eps, sinkhorn_iters))
        x_rows = publish_rows(mhc.combine(sf, pre, nl.bfloat16), f"dspark_mlp_in_{j}")
        delta = dsv41_moe_decode_layer(
            gamma_all[j], router_w_all[j], router_b_all[j], rgu_w_all.view(e4m3)[j], rd_w_all.view(e4m3)[j],
            sgu_w_all.view(e4m3)[j], sgu_s_all[j], sd_w_all.view(e4m3)[j], sd_s_all[j], rank_id, shared_rank_id,
            ep_group, tp_group, ep_size, tp_size, top_k, eps, routed_scaling_factor, swiglu_limit, x_shard=x_rows,
            routed_gate_up_weights_scale=rgu_s_all[j], routed_down_weights_scale=rd_s_all[j],
            expert_hook=background.step, rs_hook=background.finish)
        pre_prev, post, comb = background.finish()
        tiles = mhc.post(sf, post, comb, load_rows(delta))
    # ---- 3. the block rows' logits, then the Markov chain
    hin = publish_rows(mhc.combine(mhc.streams_fp32(tiles), pre_prev, nl.bfloat16), "dspark_head_in")
    nisa.core_barrier(data=hin, cores=(0, 1))
    rows = gather_head_rows(hin, vocab_group, T_SHARD, H)
    logits = nl.ndarray((NSLOT * ROWS, V_S), dtype=nl.float32, buffer=nl.shared_hbm, name="dspark_logits")
    dsv41_head_tail(rows, d_norm_w, lm_head_t, vocab_base, vocab_group, vocab_size, eps, logits)
    # logits [128 rows (slot * 8 + block row), V_S] fp32, this rank's vocab shard; each LNC program wrote the columns
    # it computed, and both read all of them below
    nisa.core_barrier(data=logits, cores=(0, 1))
    vb = _sb((NSLOT, 1), nl.int32)  # this rank's vocab base on every slot partition (stride-0 DMA)
    nisa.dma_copy(dst=vb, src=vocab_base.ap(pattern=[[0, NSLOT], [1, 1]], offset=0), **_DMA)
    vbf = _sb((NSLOT, 1))
    nisa.tensor_copy(dst=vbf, src=vb)
    mh = _sb((P_MAX, MR // P_MAX, V_S), nl.bfloat16)  # k = c * 128 + p of the 256-wide markov rank
    nisa.dma_copy(dst=mh, src=markov_head_t.ap(pattern=[[V_S, P_MAX], [P_MAX * V_S, MR // P_MAX], [1, V_S]], offset=0),
                  **_DMA)
    drafts = _sb((NSLOT, NBLK))
    for i in range(NBLK):
        # markov bias of every slot's current token: embed row [256] -> @ markov_head^T shard [256, V_S]
        tc = _sb((NSLOT, 1))
        nisa.tensor_scalar(dst=tc, data=tok, op0=nl.maximum, operand0=0.0, op1=nl.minimum, operand1=float(vocab_size - 1))
        tu = _sb((NSLOT, 1), nl.uint32)
        nisa.tensor_copy(dst=tu, src=tc)
        emb = _sb((NSLOT, MR), nl.bfloat16)
        nisa.dma_copy(dst=emb, src=markov_embed.ap(pattern=[[MR, NSLOT], [1, MR]], offset=0,
                                                   vector_offset=tu[0:NSLOT, 0:1], indirect_dim=0))
        et = _sb((P_MAX, MR // P_MAX, NSLOT), nl.bfloat16)
        pe = nl.ndarray((P_MAX, MR // P_MAX, NSLOT), dtype=nl.bfloat16, buffer=nl.psum)
        for c in range(MR // P_MAX):
            nisa.nc_transpose(dst=pe[0:P_MAX, c, 0:NSLOT], data=emb[0:NSLOT, c * P_MAX:(c + 1) * P_MAX])
        nisa.tensor_copy(dst=et, src=pe)
        l = _sb((NSLOT, V_S))
        for c0 in range(0, V_S, 512):
            cw = min(512, V_S - c0)
            ps = nl.ndarray((NSLOT, 512), dtype=nl.float32, buffer=nl.psum)
            for c in range(MR // P_MAX):
                nisa.nc_matmul(dst=ps[0:NSLOT, 0:cw], stationary=et[0:P_MAX, c, 0:NSLOT], moving=mh[0:P_MAX, c, c0:c0 + cw],
                               accumulate=(c > 0))
            base = _sb((NSLOT, 512))
            nisa.dma_copy(dst=base[0:NSLOT, 0:cw], src=logits.ap(pattern=[[ROWS * V_S, NSLOT], [1, cw]],
                                                                  offset=i * V_S + c0), **_DMA)
            nisa.tensor_tensor(dst=l[0:NSLOT, c0:c0 + cw], data1=ps[0:NSLOT, 0:cw], data2=base[0:NSLOT, 0:cw],
                               op=nl.add)
        tok = _argmax_global(l, vbf, vocab_group)
        nisa.tensor_copy(dst=drafts[0:NSLOT, i:i + 1], src=tok)
    if prg == 0:
        nisa.dma_copy(dst=io_drafts, src=drafts)
    nisa.core_barrier(data=io_drafts, cores=(0, 1))
    return io_drafts, dwin_cache

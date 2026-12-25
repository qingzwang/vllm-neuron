# SPDX-License-Identifier: Apache-2.0
"""The decode step's target program: 40 layers and the head in one kernel (Trn2 LNC2, 64 ranks).

16 slots, one a chip; a chip is 4 ranks x 2 programs = 8 lanes. A slot has 8 rows, the newest token, its 5 drafts and 2
rows of padding; rank q of the chip owns rows 2 q and 2 q + 1 and each program one of them. The routed experts and the
vocabulary are spread over all 64 ranks. A layer (Block.forward of the reference model):

    [engram, layers 1 and 14]  streams += gate * value
    pre_a, post_a, comb_a = attention mixer(streams);  x = sum pre_prev * streams
    streams = post_a * attention(attn_norm(x)) + comb_a^T streams
    pre_f, post_f, comb_f = FFN mixer(streams);        x = sum pre_a * streams
    streams = post_f * MoE(ffn_norm(x)) + comb_f^T streams;  pre_prev = pre_f

Compressed keys come from the latest KV source (layers 2, 8, 14 at ratio 2, layer 20 at ratio 1), the selection from the
latest index source (2, 8, 14, 20, 24, 28, 32, 36); layers 24 to 36 choose among layer 20's candidate blocks.

A mixer needs only the streams, so its instructions are emitted in pieces into the waits of the attention and the MoE
(``mhc.Background``)."""

import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from deepseek_v41_neuron.gk.nk import gather_head_rows, load_lane_residual_lnc2, reset_trace_names, unique_name

from . import attn_core, attn_layer, engram, fp4, fq, indexer, mhc, rows_device
from .engram_kernel import engram_device
from .head_sample import dsv41_head_tail
from .moe import dsv41_moe_decode_layer

P_MAX = 128
H = 5120
HC = 4
T_SHARD = 2
KV_SOURCES = (2, 8, 14, 20)  # they also own the index keys
INDEX_SOURCES = (2, 8, 14, 20, 24, 28, 32, 36)
CAND_SOURCE = 20
ENGRAM = (1, 14)
DSPARK_TARGETS = (37, 38, 39)
RATIOS = [0, 0] + [2] * 18 + [1] * 20
_PIPE_ATTN = 10
_PIPE_ROWS = 31
# Mixer pieces emitted into the attention's waits: row gather, lane gather, q exchange, o exchange, wo_a
_MIXER_PIECES = dict(rows=0, lanes=0, q=2, o=1, a=4)


def _own_row(tile):
    """[P, T, H1] tile -> this program's row [P, 1, H1] (a copy)."""
    _, _, h1 = tile.shape
    t = nl.ndarray((P_MAX, 1, h1), dtype=tile.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=t.reshape((P_MAX, h1)), src=tile[0:P_MAX, nl.program_id(0), 0:h1])
    return t


def _full_rows(tiles):
    """Own-row stream tiles [P, 1, H1] -> both rows [P, 2, H1] on both programs (one sendrecv of all streams)."""
    prg = nl.program_id(0)
    n = len(tiles)
    _, _, h1 = tiles[0].shape
    snd = nl.ndarray((P_MAX, n, h1), dtype=tiles[0].dtype, buffer=nl.sbuf)
    for s_ in range(n):
        nisa.tensor_copy(dst=snd[0:P_MAX, s_, 0:h1], src=tiles[s_].reshape((P_MAX, h1)))
    both = nl.ndarray((P_MAX, 2, n, h1), dtype=tiles[0].dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=both[0:P_MAX, prg, 0:n, 0:h1], src=snd)
    nisa.sendrecv(src=snd, dst=both[0:P_MAX, 1 - prg, 0:n, 0:h1], send_to_rank=1 - prg, recv_from_rank=1 - prg,
                  pipe_id=_PIPE_ROWS)
    out = []
    for s_ in range(n):
        t = nl.ndarray((P_MAX, 2, h1), dtype=tiles[0].dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=t, src=both[0:P_MAX, 0:2, s_, 0:h1])
        out.append(t)
    return out


def _publish_own_row(rows_hbm, tile):
    """This program's row tile [P, 1, H1] -> row program_id of [2, H] HBM."""
    _, _, h1 = tile.shape
    nisa.dma_copy(dst=rows_hbm.ap(pattern=[[h1, P_MAX], [H, 1], [1, h1]], offset=nl.program_id(0) * H), src=tile)


def _shared_rows(name):
    return nl.ndarray((T_SHARD, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=unique_name(name))


def _load_delta(rows_hbm):
    """This program's row of [2, H] HBM -> [P, 1, H1] SBUF."""
    h1 = H // P_MAX
    t = nl.ndarray((P_MAX, 1, h1), dtype=rows_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=rows_hbm.ap(pattern=[[h1, P_MAX], [H, 1], [1, h1]], offset=nl.program_id(0) * H))
    return t


def _latest(sources, L):
    return max(s for s in sources if s <= L)


def _layer_config(L: int) -> dict:
    return dict(ratio=RATIOS[L], kv_source=L in KV_SOURCES, index_source=L in INDEX_SOURCES,
                cand_source=L == CAND_SOURCE, cand_user=L in INDEX_SOURCES and L > CAND_SOURCE)


def dsv41_decode_giga_kernel_trn2(
    # ---- the step (host): positional inputs of this rank's slot
    cos_c, sin_c, cos_s, sin_s, cos_g2, sin_g2, win_slot, win_mask, comp_slot_r2, comp_slot_r1, carry_r2, lens_r2,
    lens_r1, last_blk,
    # sampling of the 128 rows: noise key (int32), 1 / temperature and noise sign (fp32: -1 sampled, 0 greedy)
    smp_keys, smp_inv, smp_neg,
    moe_live,  # [128, 1] fp32: 1 on the rows that hold a request's tokens
    # the rows' tokens, built on the device (rows_device.py): host ids, or indices into the previous step's tokens or
    # drafts; the 3 tokens before each slot's rows; the row of the previous step whose compressor state is the carry
    row_host_ids, row_didx, row_tidx, row_tails, carry_idx,
    # ---- attention, mixer, engram and head weights (weights.py); *_s: scales of FP8 columns
    attn_norm, w1, w2_r2, w2_r1, w2_ix, q_norm, kv_norm, comp_norm, idx_wk_t, idx_k_norm, idx_wq_b, wq_b, sinks,
    wo_a, wo_b, w1_s, wq_b_s, wo_a_s, wo_b_s, hc_attn_fn, hc_attn_aff, hc_ffn_fn, hc_ffn_aff, eng_wkv, eng_qkw, norm_w,
    lm_head_t, vocab_base, embed_shard,
    # ---- MoE weights, the routed experts as FP4 records (fp4.py)
    gamma_all, router_w_all, router_b_all, rgu_w_all, rd_w_all, sgu_w_all, sgu_s_all, sd_w_all, sd_s_all, rank_id,
    shared_rank_id,
    smp_colhash, smp_colbias,  # [128, V_s] noise hash and padding bias of this rank's vocabulary columns
    # ---- engram tables of this rank and the hash constants (engram_tables.py)
    eng_limb0, eng_limb1, eng_cc, eng_pc, eng_oc, eng_ic, eng_sfirst, eng_sheld, eng_wt0, eng_st0, eng_wt1, eng_st1,
    # ---- caches and output buffers, written in place
    win_cache, comp_r2, comp_r1, idxk_r2, idxk_r1, io_tokens, io_state, io_main_hidden,
    # ---- the previous step's outputs
    prev_tokens, prev_state, prev_drafts,
    # ---- groups and constants
    chip_group: ReplicaGroup, ep_group: ReplicaGroup, tp_group: ReplicaGroup, vocab_group: ReplicaGroup,
    q_in_chip: int, num_layers: int, eps: float, hc_eps: float, sinkhorn_iters: int, ep_size: int, tp_size: int,
    top_k: int, routed_scaling_factor: float, swiglu_limit: float, vocab_size: int,
    expert_slots: int,  # active experts of a chip evaluated by the static loop (moe_chip.py)
):
    """Returns (tokens [128, 1] uint32, states [3, 8, 1024] fp32, hidden states for the drafter [3, 2, H], the five
    caches, this rank's logits [128, V_s] fp32, counts of corrupted selection positions [2, 8, 128, 1])."""
    reset_trace_names()
    prg = nl.program_id(0)
    ids = rows_device.verify_row_ids(row_host_ids, row_didx, prev_drafts)
    ids = rows_device.token_row_ids(ids, row_tidx, prev_tokens)
    carry_r2 = rows_device.carry_rows(prev_state, carry_r2, carry_idx)
    x_shard = rows_device.embed_own_rows(ids, embed_shard, vocab_base, ep_group)
    emb_rows = engram_device(rows_device.windows(ids, row_tails), eng_limb0, eng_limb1, eng_cc, eng_pc, eng_oc, eng_ic,
                             eng_sfirst, eng_sheld, eng_wt0, eng_st0, eng_wt1, eng_st1, ep_group)
    lane = 2 * q_in_chip + prg
    keys2, keys1 = comp_r2.shape[1] // 8, comp_r1.shape[0] // 8  # a lane
    tiles2, tiles1 = (keys2, indexer.IDX_TILE // 2), (keys1, indexer.IDX_TILE)

    x0 = _own_row(load_lane_residual_lnc2(x_shard, _PIPE_ATTN))
    tiles = [x0] * HC
    pre_prev = nl.ndarray((P_MAX, 1, HC), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=pre_prev, value=0.0)
    nisa.memset(dst=pre_prev[0:P_MAX, 0:1, 0:1], value=1.0)
    all_sinks = attn_core.gather_sinks(sinks, chip_group)
    selected = candidates = None
    bad_counts = nl.ndarray((2, len(INDEX_SOURCES), P_MAX, 1), dtype=nl.float32, buffer=nl.shared_hbm, name="o_bad")
    live = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=live, src=moe_live)
    chip = dict(slots=expert_slots, live=live, q_in_chip=q_in_chip, identity=fp4.identity())
    e4m3 = nl.float8_e4m3
    for L in range(num_layers):
        cfg = _layer_config(L)
        ratio = cfg["ratio"]
        if L in ENGRAM:
            e = ENGRAM.index(L)
            tiles = _full_rows(tiles)
            kv = engram.engram(emb_rows[e], eng_wkv[e], chip_group)
            tiles = [_own_row(t) for t in engram.engram_apply(tiles, kv, 2 * q_in_chip, eng_qkw[e], eps)]
        if L in DSPARK_TARGETS:
            _publish_own_row(io_main_hidden[DSPARK_TARGETS.index(L)],
                             mhc.mean_streams(mhc.streams_fp32(tiles), nl.bfloat16))
        # ---- attention
        mixer = mhc.load_mixer_weights(hc_attn_fn[L], hc_attn_aff[L], HC, H // P_MAX)
        sf = mhc.streams_fp32(tiles)
        x = mhc.combine(sf, pre_prev, nl.bfloat16)
        norm = nl.ndarray((P_MAX, H // P_MAX), dtype=attn_norm.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=norm, src=attn_norm[L].ap(pattern=[[H // P_MAX, P_MAX], [1, H // P_MAX]], offset=0))
        x = fq.rmsnorm_spread(x.reshape((P_MAX, H // P_MAX)), norm, eps).reshape((P_MAX, 1, H // P_MAX))
        x_rows = _shared_rows(f"attn_in_L{L}")
        _publish_own_row(x_rows, x)
        nisa.core_barrier(data=x_rows, cores=(0, 1))
        w = dict(w1=w1.view(e4m3)[L], wq_b=wq_b.view(e4m3)[L], wo_a=wo_a.view(e4m3)[L], wo_b=wo_b.view(e4m3)[L],
                 w1_s=w1_s[L], wq_b_s=wq_b_s[L], wo_a_s=wo_a_s[L], wo_b_s=wo_b_s[L], q_norm=q_norm[L],
                 kv_norm=kv_norm[L])
        caches = dict(win=win_cache[L])
        step = dict(cos_q=cos_c if ratio else cos_s, sin_q=sin_c if ratio else sin_s, win_slot=win_slot,
                    win_mask=win_mask)
        source = KV_SOURCES.index(_latest(KV_SOURCES, L)) if ratio else None
        if ratio == 2:
            caches.update(comp=comp_r2[source], idxk=idxk_r2[source])
            step.update(cos_g=cos_g2, sin_g=sin_g2, comp_slot=comp_slot_r2, carry=carry_r2[source], lens=lens_r2)
        elif ratio == 1:
            caches.update(comp=comp_r1, idxk=idxk_r1)
            step.update(cos_g=cos_c, sin_g=sin_c, comp_slot=comp_slot_r1, lens=lens_r1, last_blk=last_blk)
        if cfg["kv_source"]:
            w.update(comp_norm=comp_norm[source], idx_wk_t=idx_wk_t[source], idx_k_norm=idx_k_norm[source],
                     w2=w2_r2[source] if ratio == 2 else w2_r1[0])
        elif cfg["index_source"]:
            w["w2"] = w2_ix[INDEX_SOURCES.index(L) - len(KV_SOURCES)]
        if cfg["index_source"]:
            w["idx_wq_b"] = idx_wq_b[INDEX_SOURCES.index(L)]
        out_rows = _shared_rows(f"attn_out_L{L}")
        background = mhc.Background(mhc.mixer_gen(sf, mixer, eps, hc_eps, sinkhorn_iters))
        hooks = {name: background.pieces(n) for name, n in _MIXER_PIECES.items()} | {"rs": background.finish}
        selected, candidates, state, bad = attn_layer.target_layer(
            x_rows, w, caches, step, cfg, lane, tiles2 if ratio == 2 else tiles1, selected, candidates, (all_sinks, L),
            out_rows, chip_group, eps, hooks)
        if bad:
            total = bad[0]
            if len(bad) == 2:
                total = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=total, data1=bad[0], data2=bad[1], op=nl.add)
            nisa.dma_copy(dst=bad_counts[prg][INDEX_SOURCES.index(L)], src=total)
        if state is not None and prg == 0:
            nisa.dma_copy(dst=io_state[source], src=state)
        pre, post, comb = background.finish()
        tiles = mhc.post(sf, post, comb, _load_delta(out_rows))
        # ---- MoE
        mixer = mhc.load_mixer_weights(hc_ffn_fn[L], hc_ffn_aff[L], HC, H // P_MAX)
        sf = mhc.streams_fp32(tiles)
        background = mhc.Background(mhc.mixer_gen(sf, mixer, eps, hc_eps, sinkhorn_iters))
        delta = dsv41_moe_decode_layer(
            gamma_all[L], router_w_all[L], router_b_all[L], rgu_w_all[L], rd_w_all[L], sgu_w_all.view(e4m3)[L],
            sgu_s_all[L], sd_w_all.view(e4m3)[L], sd_s_all[L], rank_id, shared_rank_id, ep_group, tp_group, ep_size,
            tp_size, top_k, eps, routed_scaling_factor, swiglu_limit, x_tile=mhc.combine(sf, pre, nl.bfloat16),
            chip=chip, expert_hook=background.step, rs_hook=background.finish)
        pre_prev, post, comb = background.finish()
        tiles = mhc.post(sf, post, comb, _load_delta(delta))
    for t in (io_state, io_main_hidden):
        nisa.core_barrier(data=t, cores=(0, 1))
    # ---- head
    head_in = nl.ndarray((T_SHARD, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="dsv41_head_in")
    _publish_own_row(head_in, mhc.combine(mhc.streams_fp32(tiles), pre_prev, nl.bfloat16))
    nisa.core_barrier(data=head_in, cores=(0, 1))
    rows = gather_head_rows(head_in, vocab_group, T_SHARD, H)
    logits = nl.ndarray((rows.shape[0], lm_head_t.shape[1]), dtype=nl.float32, buffer=nl.shared_hbm, name="dsv41_logits")
    tokens = dsv41_head_tail(rows, norm_w, lm_head_t, vocab_base, vocab_group, vocab_size, eps, logits,
                             sample=dict(colhash=smp_colhash, colbias=smp_colbias, keys=smp_keys, inv=smp_inv, neg=smp_neg))
    nisa.core_barrier(data=logits, cores=(0, 1))
    if prg == 0:
        nisa.dma_copy(dst=io_tokens, src=tokens)
    for t in (io_tokens, bad_counts):
        nisa.core_barrier(data=t, cores=(0, 1))
    return (io_tokens, io_state, io_main_hidden, win_cache, comp_r2, comp_r1, idxk_r2, idxk_r1, logits, bad_counts)

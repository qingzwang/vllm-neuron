# SPDX-License-Identifier: Apache-2.0
"""One decode attention layer on a chip: front (attn_front.py) -> key selection (indexer.py) -> attention (attn_core.py).

w: the layer's weights; caches: win / comp / idxk (HBM, written in place); step: the step's inputs."""

from . import attn_core, attn_front, indexer

SOFTMAX_SCALE = 512**-0.5
LIVE_ROWS = 6  # the newest token and its 5 drafts; the other 2 rows of a slot are padding


def target_layer(x_rows, w, caches, step, cfg, lane, tiles, selected, candidates, sinks, out_rows, chip_group, eps, hooks):
    """x_rows: this rank's normed rows. ``selected``: the keys the previous index source chose, ``candidates``: layer 20's
    blocks. Returns both for the next layer, the compressor's states and the counts of corrupted positions."""
    fr = attn_front.attn_front(
        x_rows, None, w["w1"], w.get("w2"), w["q_norm"], w["kv_norm"], step["cos_q"], step["sin_q"], step["win_slot"],
        caches["win"], chip_group, cfg["ratio"], cfg["kv_source"], cfg["index_source"], eps, act_quant=False,
        w1_s=w["w1_s"], comp_norm_w=w.get("comp_norm"), idx_wk_t=w.get("idx_wk_t"), idx_k_norm_w=w.get("idx_k_norm"),
        cos_g=step.get("cos_g"), sin_g=step.get("sin_g"), comp_slot=step.get("comp_slot"), carry_in=step.get("carry"),
        comp_cache=caches.get("comp"), idxk_cache=caches.get("idxk"), ag_hooks=(hooks["rows"], hooks["lanes"]))
    bad = []
    if cfg["index_source"]:
        q_t = indexer.idx_query(fr["qr"], w["idx_wq_b"], fr["cos_q"], fr["sin_q"])
        weights = indexer.head_weights(fr["widx"])
        if cfg["cand_user"]:
            selected, count = indexer.select_candidates(q_t, weights, caches["idxk"], step["lens"], lane, candidates,
                                                        tiles[0], chip_group)
            bad = [count]
        else:
            selected, blocks, bad = indexer.select(q_t, weights, caches["idxk"], step["lens"], lane, *tiles, chip_group,
                                                   last_blk=step["last_blk"] if cfg["cand_source"] else None)
            candidates = blocks or candidates
    attn_core.target_core(fr["qr"], step["cos_q"], step["sin_q"], w, sinks, caches["win"], step["win_mask"],
                          caches.get("comp"), selected if cfg["ratio"] else None, out_rows, lane, LIVE_ROWS, chip_group,
                          SOFTMAX_SCALE, hooks)
    return selected, candidates, fr.get("state"), bad


def drafter_layer(x_rows, w, win_cache, step, out_rows, chip_group, eps, row_hook, rs_hook):
    """The draft block attends over the drafter's window only."""
    fr = attn_front.attn_front(x_rows, w["attn_norm"], w["w1"], None, w["q_norm"], w["kv_norm"], step["cos_q"],
                               step["sin_q"], step["win_slot"], win_cache, chip_group, 0, False, False, eps,
                               act_quant=True)
    attn_core.drafter_core(fr["qr"], step["cos_q"], step["sin_q"], w, w["sinks"], win_cache, step["win_mask"], out_rows,
                           chip_group, SOFTMAX_SCALE, row_hook, rs_hook)

# SPDX-License-Identifier: Apache-2.0
"""The prefill's device kernels as functions on torch tensors."""

from __future__ import annotations

import torch

from deepseek_v41_neuron.compat import wrap_nki
from deepseek_v41_neuron.cp import layout as L
from deepseek_v41_neuron.cp.kernels import (
    ctx_into,
    engram_pf,
    idx_read8,
    kv_src_rec,
    sparse_attn_fp8,
    tail_gather,
    tail_index_cp,
    take,
)
from deepseek_v41_neuron.gk.fp4 import EXPERTS
from deepseek_v41_neuron.pf.kernels import (
    a1_fix,
    actq,
    attn_front,
    coll_kernels,
    dispatch,
    hc,
    index_front,
    kv_src,
    linear,
    moe_fp4,
    o_path,
    route,
)
from deepseek_v41_neuron.pf.ops import EPS, HC_EPS

CORES = 2  # physical cores of a rank
SELECTED = 512  # context rows a query attends to
CANDIDATES = 1024  # of the encoder's search, which ranks them again in fp32
KEY_SCALE = 2.0**-5  # of the FP8 index keys
_EXPERT_SLOTS = 14  # active experts of a chip that the tail's kernel takes at once
_SINKHORN = 20
_CP, _TP = L.cp_groups(), L.tp_groups()


def _row(x):
    return x.float().reshape(1, -1).contiguous()


def _c(x):
    return x.contiguous()


class Kernels:
    """Wrapped once here: traced code only looks the wrappers up."""

    def __init__(self):
        def two(kernel, **options):
            return wrap_nki(kernel, **options)[CORES]

        self._hc_front, self._hc_post = two(hc.hc_front_kernel), two(hc.hc_post_kernel)
        self._attn_front, self._o_path = two(attn_front.attn_front_fp8_kernel), two(o_path.o_path_fp8_kernel)
        self._attention = two(sparse_attn_fp8.sparse_attn_prefill_rec_epi)
        self._linear, self._linear_bf16 = two(linear.linear_fp8_kernel), two(linear.linear_kernel)
        self._shared_mlp, self._act_quant = two(linear.shared_mlp_fp8_kernel), two(actq.act_quant_kernel)
        self._pack = two(actq.pack_kernel)
        self._route, self._dispatch = two(route.route_kernel), two(dispatch.dispatch_kernel)
        self._experts, self._experts_of_rows = two(moe_fp4.moe_fp4_kernel), two(moe_fp4.moe_fp4_rows_kernel)
        self._index_front, self._key_scan = two(index_front.index_front_kernel), two(tail_index_cp.key_scan_kernel)
        self._key_scores, self._rms_norm = two(a1_fix.rerank_score_kernel), two(a1_fix.rmsnorm_rows_kernel)
        self._engram_gate = two(a1_fix.engram_gate_kernel)
        self.engram_rows, self.engram_decode = two(engram_pf.engram_rows_kernel), two(engram_pf.engram_decode_kernel)
        self._compress, self._records = two(kv_src.kv_src_kernel), two(kv_src_rec.rec_enc_y_kernel)
        self._take = two(take.take_rows_kernel)
        self._gather_kv = two(coll_kernels.cp_tp_gather_kernel)
        self._gather_rows = two(ctx_into.ctx_gather_into_kernel)
        self._gather_tiles = two(ctx_into.key_gather_into_kernel)
        self._read_keys = two(idx_read8.idx_fp8_into_kernel)
        self._gather_window = two(tail_gather.tail_ctx_gather_kernel)
        self._tail_scan, self._tail_scan_masked = two(tail_index_cp.tail_l20_rt_kernel), two(tail_index_cp.tail_cand_m_rt_kernel)
        self._merge_keys, self._merge_blocks = two(tail_index_cp.tail_merge_keys_kernel), two(tail_index_cp.tail_merge_blocks_kernel)
        self._block_mask = two(tail_index_cp.cand_mask_kernel)

    # ---- residual streams and attention
    def hc_front(self, h, mix, fn, scale, base, norm):
        x, out = self._hc_front(_c(h.flatten(1)), _c(mix.float()), _c(fn), _row(scale), _row(base), _row(norm), EPS, HC_EPS,
                                _SINKHORN)
        return x, out[:, :4], out[:, 4:8], out[:, 8:].reshape(-1, 4, 4)

    def hc_post(self, y, h, post, comb):
        out = torch.cat([torch.zeros_like(post), post, comb.flatten(1)], 1).float()
        return self._hc_post(_c(y), _c(h.flatten(1)), _c(out)).view(h.shape)

    def attn_front(self, x, W, cos, sin):
        """(the queries' low-rank half [R, 1280], the window KV [R, 512])."""
        return self._attn_front(_c(x), W["wq_a_q"], W["wq_a_s"], W["wkv_q"], W["wkv_s"], _row(W["q_norm"]),
                                _row(W["kv_norm"]), _c(cos.float()), _c(sin.float()), EPS)

    def linear(self, x, codes, scales):
        return self._linear(_c(x), codes, scales, True)

    def linear_bf16(self, x, w):
        return self._linear_bf16(_c(x), w, False)

    def o_path(self, o, wo_a, wo_a_scale, wo_b, wo_b_scale):
        return self._o_path(_c(o), wo_a, wo_a_scale, wo_b, wo_b_scale)

    def attention(self, q, window, records, rows, sink, scale, cos, sin):
        """q [R, 64, 512]; rows [R, 128 + 512]: rows of ``window`` and of ``records`` that each query sees, -1: none."""
        rows = _c(rows.to(torch.int32))
        offsets = _c(sparse_attn_fp8.gather_offsets(rows))
        return self._attention(_c(q), _c(window), _c(records), rows, offsets, _c(sink.float().repeat(2)), _c(cos.float()),
                               _c(sin.float()), float(scale))

    def gather_kv(self, x):
        """All ranks' rows of x [r, W] in world order: over the chips, then over a chip's ranks."""
        r, width = x.shape
        out = self._gather_kv(_c(x), cp_cells=_CP, tp_cells=_TP)
        return out.view(L.TP, L.CP, r, width).transpose(0, 1).reshape(-1, width)

    def act_quant(self, x):
        pad = -x.shape[0] % 256
        y = self._act_quant(_c(torch.cat([x, x.new_zeros(pad, x.shape[1])]) if pad else x))
        return y[: x.shape[0]] if pad else y

    def rms_norm(self, x, w):
        return self._rms_norm(_c(x), _row(w), EPS)

    def engram_gate(self, W, h, rows):
        kv = self.linear(rows, W["eg_wkv_q"], W["eg_wkv_s"])
        return self._engram_gate(_c(h.flatten(1)), _c(kv), _c(W["eg_qk"].float()), EPS).view(h.shape)

    # ---- feed-forward
    def route(self, x, w, bias, scale):
        """(weights fp32 [R, 6], experts [R, 6])."""
        return self._route(_c(x), w, _row(bias), float(scale))

    def pack(self, x):
        """act_quant(x) as the FP8 records that the experts read, uint8 [R, 5120 + 64]."""
        return self._pack(_c(x))

    def shared_mlp(self, records, first, rows, W, limit):
        """The shared expert on ``rows`` of the records, from row ``first``."""
        return self._shared_mlp(_c(records), first.to(torch.int32).reshape(1, 1), rows, W["sh_w1_q"], W["sh_w1_s"], W["sh_w3_q"], W["sh_w3_s"], W["sh_w2_q"], W["sh_w2_s"],
                                float(limit))

    def experts(self, x, weights, choice, first, gate_up, down, limit=10.0):
        """The chip's experts over the records x of all rows, a rank's quarter of the intermediates."""
        affinity, tokens, expert, start, trips = self._dispatch(_c(weights), _c(choice.to(torch.int32)),
                                                                first.to(torch.int32).reshape(1, 1), EXPERTS, moe_fp4.BLOCK)
        return self._experts(trips, _c(x), affinity, gate_up, down, tokens, expert, start, moe_fp4.BLOCK, limit)

    def experts_of_rows(self, x, affinity, rows, gate_up, down, limit=10.0):
        """As ``experts`` for 128 of the rows; the others are zero."""
        return self._experts_of_rows(_c(x), _c(affinity.to(torch.bfloat16)), rows.to(torch.int32).reshape(-1, 1), gate_up,
                                     down, _EXPERT_SLOTS, limit)

    # ---- stores
    def take(self, store, rows):
        """Rows of a store [N, W], zeros for -1."""
        return self._take(_c(store), rows.to(torch.int32).reshape(-1, 1))

    def take_pages(self, store, pages, sub: int = 1):
        """The rows of ``pages`` of a store that keeps ``sub`` rows a page, read by whole pages."""
        width = store.shape[1]
        return self.take(store.reshape(-1, sub * width), pages).reshape(-1, width)

    # ---- compressed context
    def compress(self, x, W, cos, sin):
        """(compressed KV [R / 2, 512], index keys [R / 2, 128], carry [R, 1024]) of the rows' pairs."""
        return self._compress(_c(x), W["cmp_wkv"], W["cmp_wgate"], _row(W["cmp_norm"]), W["idx_wk"], _row(W["idx_knorm"]),
                              _c(cos.float()), _c(sin.float()), EPS)

    def records(self, rows, keys, block):
        """FP8 records of compressed rows, index-key tiles of ``block`` keys, and counts of what they round [n, 3]."""
        return self._records(_c(rows), _c(keys), block)

    def gather_window(self, x, live, tag):
        return self._gather_window(_c(x), live.reshape(1, 1), pieces=1, cp_cells=_CP, tp_cells=_TP, tag=tag)

    def gather_rows(self, x, live, pieces, out, tag):
        """All ranks' records of the context into ``out``, in ``layout.context_row`` order; only the live pieces."""
        return self._gather_rows(_c(x), live.reshape(1, 1), out, pieces=pieces, cp_cells=_CP, tp_cells=_TP, tag=tag)

    def gather_tiles(self, x, live, pieces, out, tag):
        """The index-key tiles of all chips into ``out``, by position."""
        return self._gather_tiles(_c(x), live.reshape(1, 1), out, pieces=pieces, block=1, cp_cells=_CP, tag=tag)

    def read_keys(self, tiles, count, out, block):
        """The first ``count`` keys of the tiles as FP8 rows in ``out``, zeros after them."""
        span = torch.cat([torch.zeros_like(count), count]).reshape(1, 2)
        return self._read_keys(_c(tiles), span, out, kb=block)

    def index_front(self, qr, x, W, cos, sin):
        """(index queries [R, 32, 128], the weights of their 32 heads [R, 32])."""
        q, w = self._index_front(_c(qr), _c(x), W["idx_wq_b"], W["idx_wproj"], _c(cos.float()), _c(sin.float()),
                                 128**-0.5 * 32**-0.5)
        return q.view(-1, 32, 128), w

    def top_keys(self, q, keys, w, bound, count):
        """The 512 best keys of each query among keys [0, bound], as sorted positions [R, 512], -1 beyond them."""
        segment, best = tail_index_cp.geometry(keys.shape[0])[0], []
        trips, columns = tail_index_cp.live(count, keys.shape[0], CANDIDATES)
        for i in range(0, q.shape[0], 128):
            R = min(128, q.shape[0] - i)
            queries = self._search_queries(q[i : i + R], w[i : i + R], bound[i : i + R])
            kv, ki = self._key_scan(queries[0], _c(keys), *queries[1:], trips, -(-R // 8), CANDIDATES, tag="enc_scan")
            best.append(self._merge_keys(kv, ki, columns, segment, -(-R // 8), CANDIDATES, tag="enc_keys")[:R])
        return self._exact(torch.cat(best), q, keys, w * KEY_SCALE, bound)

    def _exact(self, found, q, keys, w, bound):
        """The kernel ranks bf16 sums, and returns more candidates than needed: rank those by fp32 sums, ties to the
        lowest position. Positions are sorted as fp32: integer sorts compile to a slow radix sort."""
        position = torch.sort(found.to(torch.float32), dim=-1).values.to(torch.int32)
        legal = (position >= 0) & (position <= bound[:, None])
        rows = keys.index_select(0, position.clamp(min=0).reshape(-1).to(torch.int64)).reshape(*position.shape, -1)
        score = self._key_scores(_c(q), _c(rows.to(torch.bfloat16)), _c(w.float()))
        score = torch.where(legal, score, torch.full_like(score, float("-inf")))
        index, none = score.topk(SELECTED, dim=-1).indices, 1 << 30
        best = torch.where(legal.gather(1, index), position.gather(1, index), torch.full_like(index, none, dtype=torch.int32))
        best = torch.sort(best.to(torch.float32), dim=-1).values.to(torch.int32)
        return torch.where(best >= none, torch.full_like(best, -1), best)

    # ---- the tail's searches over the whole context: q [R <= 128, 32, 128], keys [positions, 128]
    def tail_search(self, q, keys, w, bound, end, tag):
        """(the 512 best keys of each query [R, 512] in no order, the mask of its 2048 best blocks of 8 keys)."""
        R, n = q.shape[0], keys.shape[0]
        segment, _, blocks, _, block_segment, block_segments = tail_index_cp.geometry(n)
        trips, columns = tail_index_cp.live(end, n)
        rows = -(-R // 8)
        q, w, bound = self._search_queries(q, w, bound)
        kv, ki, bv, bi = self._tail_scan(q, _c(keys), w, bound, trips, rows, tag=tag)
        found = self._merge_keys(kv, ki, columns, segment, rows, SELECTED, tag=f"{tag}_keys")[:R]
        width = torch.full((1, 1), bv.shape[1], dtype=torch.int32, device=q.device)
        best = self._merge_blocks(bv, bi, width, block_segment, block_segments, blocks, rows, tag=f"{tag}_blocks")
        best = torch.cat([best[:R], best.new_full((128 - R, best.shape[1]), -1)]) if R < 128 else best
        return found, self._block_mask(_c(best), n // tail_index_cp.BS, R)

    def tail_search_masked(self, q, keys, w, bound, mask, end, tag):
        """The 512 best keys of each query inside its blocks."""
        n, R, rows = keys.shape[0], q.shape[0], -(-q.shape[0] // 8)
        trips, columns = tail_index_cp.live(end, n)
        q, w, bound = self._search_queries(q, w, bound)
        kv, ki = self._tail_scan_masked(q, _c(keys), w, bound, trips, mask, rows, tag=tag)
        return self._merge_keys(kv, ki, columns, tail_index_cp.geometry(n)[0], rows, SELECTED, tag=f"{tag}_keys")[:R]

    @staticmethod
    def _search_queries(q, w, bound):
        pad = 128 - q.shape[0]
        w = w.float() * 128**0.5 * KEY_SCALE
        bound = torch.cat([bound.float(), torch.full((pad,), -1.0, device=q.device)])
        return _c(torch.cat([q, q.new_zeros(pad, *q.shape[1:])])), _c(torch.cat([w, w.new_zeros(pad, 32)])), bound.reshape(128, 1)

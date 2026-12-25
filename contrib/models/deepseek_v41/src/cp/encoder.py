# SPDX-License-Identifier: Apache-2.0
"""The encoder of a prefill chunk: layers 0-19 and the compressor of layer 20, over all rows of the chunk.

Four launches of three programs: the embedding, Engram rows and layers 0-1; one program for layers 2-7 and 8-13 (weights
and stores are inputs); layers 14-19 with the compressor of layer 20. The first layer of a group writes the compressed KV
of the chunk into the stores, then gathers the compressed context of the whole request once for the six layers."""

from __future__ import annotations

import logging

import torch

from deepseek_v41_neuron.cp import layout as L
from deepseek_v41_neuron.cp.layer import SCALE, ffn, front, outputs, queries
from deepseek_v41_neuron.pf import ops
from deepseek_v41_neuron.pf.quant import fp4_e4m3_fq, fp4_fq

logger = logging.getLogger(__name__)

GROUPS = (2, 8, 14)  # first layers of the groups that share a compressed context


class Encoder:
    def __init__(self, programs, kernels, comm, cfg, weights, rank, device, embedding, engram, context):
        """embedding: this rank's rows of the vocabulary; engram: the inputs of the look-up; context: buffers."""
        self.programs, self.k, self.comm, self.cfg, self.W = programs, kernels, comm, cfg, weights
        self.embedding, self.engram = embedding, engram
        self.first_token = torch.tensor([rank * embedding.shape[0]], device=device)
        self.context = [context[n] for n in ("comp2", "keys2", "tiles2")]
        self.inexact = torch.zeros(1, 3, dtype=torch.int32, device=device)  # see _write_records

    def run(self, stores: dict, st: dict, rows: int, pages: int, pieces: int):
        """One chunk -> (h, mix, carry [3, 1, 1024]). carry: the compressors' state for an odd prompt's last group."""
        W, run = self.W, self.programs.run
        h, mix, engram14 = run(f"enc_first_{rows}_{pages}", self._first, W[0], W[1], self.embedding, self.first_token,
                               self.engram, st, stores["win0"], stores["win1"])

        def group(Ws, h, mix, st, context, inexact, *slots):
            return self._group(Ws, h, mix, st, context, inexact, slots, pages, pieces, f"g{rows}")

        def last(Ws, W20, h, mix, engram14, st, context, inexact, cmp1, idx1, carry0, carry1, *slots):
            h, mix, carry2 = self._group(Ws, h, mix, st, context, inexact, slots, pages, pieces, f"g{rows}", engram14)
            done = self._compress20(W20, h, mix, st, cmp1, idx1, inexact)
            own = torch.stack([c.float().index_select(0, st["carry_row"]) for c in (carry0, carry1, carry2)])
            own = (own * st["carry_mine"]).reshape(1, -1)
            carry = self.comm.world_gather(own).index_select(0, st["carry_owner"]).reshape(3, 1, 1024)
            return h, mix, carry, done

        carries = []
        for g, first in enumerate(GROUPS[:2]):
            h, mix, carry = run(f"enc_group_{rows}_{pages}", group, W[first : first + 6], h, mix, st, self.context,
                                self.inexact, *self._slots(stores, g))
            carries.append(carry)
        h, mix, carry, _ = run(f"enc_last_{rows}_{pages}", last, W[14:20], W[20], h, mix, engram14, st, self.context,
                               self.inexact, stores["cmp1"], stores["idx1"], *carries, *self._slots(stores, 2))
        return h, mix, carry

    @staticmethod
    def _slots(stores, g: int) -> list:
        return [stores[f"win{GROUPS[g] + j}"] for j in range(6)] + [stores[f"cmp2_{g}"], stores[f"idx2_{g}"]]

    # ---- traced code
    def _first(self, W0, W1, embedding, first_token, engram, st, win0, win1):
        k, comm = self.k, self.comm
        tokens, at = st["tokens"].to(torch.int64), st["token_at"]
        windows = torch.stack([tokens.index_select(0, at - s) for s in range(4)], 1).to(torch.int32)
        token = torch.where(st["token_real"] > 0, tokens.index_select(0, at), torch.zeros_like(at))
        # each rank looks up the rows of its part of the vocabulary, the others contribute zeros
        mine = (token >= first_token) & (token < first_token + embedding.shape[0])
        rows = embedding.index_select(0, torch.where(mine, token - first_token, torch.zeros_like(token)))
        x = comm.world_scatter(torch.where(mine[:, None], rows, torch.zeros_like(rows)))
        codes = comm.world_scatter(k.engram_rows(windows.contiguous(), *engram))
        R = codes.shape[0]
        engram = k.engram_decode(codes.reshape(R * 48, 264).contiguous()).reshape(R, 2, 6144)
        h = x.unsqueeze(1).expand(-1, ops.HC, -1).contiguous()
        mix = torch.zeros(R, ops.HC, dtype=torch.float32, device=h.device)
        mix[:, 0] = 1.0
        # these layers see the window only: no context row, and one record that nothing reads
        none = torch.full((R, 512), -1, dtype=torch.int32, device=h.device)
        unused = torch.zeros(1, L.RECORD_W, dtype=torch.bfloat16, device=h.device)
        for layer, W, win in ((0, W0, win0), (1, W1, win1)):
            if layer == 1:
                h = k.engram_gate(W, h, engram[:, 0])
            h, mix, _ = self._attention(W, "base", h, mix, st, win, unused, none, f"p{layer}")
            h, mix = ffn(k, comm, W, self.cfg, h, mix, st)
        return h, mix, engram[:, 1].contiguous()

    def _group(self, Ws, h, mix, st, context, inexact, slots, pages, pieces, tag, engram=None):
        k = self.k
        *windows, cmp2, idx2 = slots
        records, keys, tiles = context
        if engram is not None:
            h = k.engram_gate(Ws[0], h, engram)
        x = front(k, Ws[0], "attn", h, mix)[0]
        compressed, index_keys, carry = k.compress(x, Ws[0], st["cos_group"], st["sin_group"])
        self._write_records(compressed, index_keys, cmp2, idx2, st["groups_slots"], st["groups_take"], st["group_tiles"],
                            L.GROUPS, inexact)
        live = st["live_pieces"]
        records = k.gather_rows(cmp2.index_select(0, st["groups_read"]), live, pieces, records, f"{tag}c")
        tiles = k.gather_tiles(idx2.index_select(0, st["pages"]), live, pieces, tiles, f"{tag}t")
        keys = k.read_keys(tiles, st["groups_valid"], keys, L.GROUPS)

        def select(x, qr):
            q, w = k.index_front(qr, x, Ws[0], st["cos_comp"], st["sin_comp"])
            bound = st["groups_visible"]
            found = k.top_keys(q, keys, w, bound, st["groups_valid"])
            found = torch.where(found <= bound[:, None], found, torch.full_like(found, -1))
            return L.selected_rows(found, pages, pieces, L.CMP2_SUB)

        context = select  # the first layer selects for all six
        for j, W in enumerate(Ws):
            h, mix, context = self._attention(W, "comp", h, mix, st, windows[j], records, context, f"{tag}{j}")
            h, mix = ffn(k, self.comm, W, self.cfg, h, mix, st)
        return h, mix, carry

    def _attention(self, W, rope, h, mix, st, store, records, context, tag):
        """The window comes from the layer's store: the chunk's rows are written first, then its pages are gathered.
        ``context``: the rows of ``records`` that each query sees [R, 512], or what selects them. Also returned."""
        k, comm = self.k, self.comm
        cos, sin = st[f"cos_{rope}"], st[f"sin_{rope}"]
        x, mix, post, comb = front(k, W, "attn", h, mix)
        qr, kv = k.attn_front(x, W, cos, sin)
        store.index_put_((st["window_slots"],), comm.tp_gather(kv).index_select(0, st["window_take"]))
        window = k.gather_window(store.index_select(0, st["window_read"]), st["one_piece"], f"{tag}w")
        q = queries(k, comm, W, qr, st["tp_rows"])
        if callable(context):
            context = context(x, qr)
        o = k.attention(q, window, records, torch.cat([st["window_rows"], context], 1), W["attn_sink"], SCALE, cos, sin)
        return k.hc_post(outputs(k, comm, W, o, st["tp_heads"]), h, post, comb), mix, context

    def _compress20(self, W, h, mix, st, cmp1, idx1, inexact):
        """Layer 20's compressed KV and index keys, one of each a position: the context of the decoder layers."""
        k = self.k
        x = front(k, W, "attn", h, mix)[0]
        cos, sin = st["cos_comp"], st["sin_comp"]
        rows = k.rms_norm(k.linear_bf16(x, W["cmp_wkv"]), W["cmp_norm"])
        keys = ops.rope(k.rms_norm(k.linear_bf16(rows, W["idx_wk"]), W["idx_knorm"]), cos, sin)
        rows = fp4_e4m3_fq(ops.rope(rows, cos, sin), 16)
        return self._write_records(rows, fp4_fq(keys), cmp1, idx1, st["window_slots"], st["window_take"], st["key_tiles"],
                                   L.BLOCK, inexact)

    def _write_records(self, rows, keys, row_store, key_store, slots, take, tiles, block, inexact):
        """``inexact`` counts what the readers would get wrong: [keys that do not fit the common scale 2^-5, keys the FP8
        codes do not hold exactly, such rows]. The model's own quantization of both makes all three 0."""
        records, key_tiles, flags = self.k.records(self.comm.tp_gather(rows), self.comm.tp_gather(keys), block)
        row_store.index_put_((slots,), records.index_select(0, take))
        key_store.index_put_((tiles,), key_tiles)
        inexact.add_(flags.sum(0, keepdim=True).to(torch.int32))
        return records[:1]

    def check(self) -> None:
        counts = self.inexact.cpu().reshape(-1).tolist()
        if any(counts):
            logger.error("compressed KV records are not exact (keys off the scale, keys, rows): %s", counts)

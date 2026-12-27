# SPDX-License-Identifier: Apache-2.0
"""The decoder tail of a prompt: layers 20-39 on its last rows, the draft layers' windows and the first token's logits.

Layers 20-39 read the compressed KV of layer 20 (every position, from the stores) and a window of 128 positions, so the
tokens that follow the prompt need their KV only for the last 128 positions."""

from __future__ import annotations

import torch

from deepseek_v41_neuron.cp import layout as L
from deepseek_v41_neuron.cp.layer import SCALE, ffn, front, outputs, queries
from deepseek_v41_neuron.pf import ops
from deepseek_v41_neuron.pf.quant import act_quant_fq


class Tail:
    def __init__(self, programs, kernels, comm, cfg, weights, draft_weights, head, norm, tp_rank: int, context):
        """draft_weights: the draft layers' window projections; head [V / 64, 5120] and norm: this rank's LM head."""
        self.programs, self.k, self.comm, self.cfg, self.W = programs, kernels, comm, cfg, weights
        self.draft_weights, self.head, self.norm = draft_weights, head, norm
        self.t = tp_rank
        self.context = [context[n] for n in ("comp1", "keys1", "tiles1")]

    def run(self, stores, st: dict, rows: int, h, mix, pages: int, pieces: int) -> dict:
        """h, mix: the last encoder call's rows (``rows`` of them on all ranks). Returns {"logits" [64, V / 64],
        "win_tail" [20, 128, 512], "dspark_win" [3, 128, 512]}, the same on every rank."""
        run, W = self.programs.run, self.W
        run(f"tail_context_{pages}", lambda *a: self._gather(*a, pieces), stores["cmp1"], stores["idx1"], st, *self.context)
        h, mix = run(f"tail_rows_{rows}", self._rows, h, mix, st)
        records, keys, _ = self.context
        mask, windows, hidden = None, [], None
        for first in range(20, 40, 4):
            Ws = W[first : first + 4]
            if first == 20:
                h, mix, mask, win = run(f"tail_first_{pages}", lambda *a: self._layers(*a, None, "a", pages, pieces),
                                        Ws, h, mix, st, records, keys)
            elif first < 36:
                h, mix, _, win = run(f"tail_middle_{pages}", lambda *a: self._layers(*a, "b", pages, pieces),
                                     Ws, h, mix, st, records, keys, mask)
            else:
                h, mix, _, win, hidden = run(f"tail_last_{pages}", lambda *a: self._layers(*a, "c", pages, pieces, True),
                                             Ws, h, mix, st, records, keys, mask)
            windows += win
        logits, draft, windows = run("tail_head", self._finish, self.draft_weights, self.head, self.norm, h, mix, hidden, st,
                                     windows)
        return {"logits": logits, "win_tail": windows, "dspark_win": draft}

    def window_head(self, stores, st):
        """The last 136 window rows of layers 0-19 [20, 136, 512], from the stores of all ranks."""

        def program(st, *stores):
            rows = torch.stack([w.index_select(0, st["read"]) for w in stores], 1)  # [8, 20, 512]
            rows = self.comm.world_gather(rows.reshape(rows.shape[0], -1)).index_select(0, st["pick"])
            rows = rows.reshape(-1, len(stores), L.KV_W).transpose(0, 1)
            return (rows * st["mask"].to(rows.dtype)).contiguous()

        return self.programs.run("window_head", program, st, *(stores[f"win{i}"] for i in range(20)))

    # ---- traced code
    def _gather(self, cmp1, idx1, st, records, keys, tiles, pieces):
        k, live = self.k, st["live_pieces"]
        records = k.gather_rows(k.take_pages(cmp1, st["pages"], L.WIN_SUB), live, pieces, records, "tail_rows")
        tiles = k.gather_tiles(k.take_pages(idx1, st["pages"]), live, pieces, tiles, "tail_tiles")
        k.read_keys(tiles, st["context_end"], keys, L.BLOCK)
        return records[:1]

    def _rows(self, h, mix, st):
        """The tail's rows of the encoder's output: they are on the same CP index, spread over its four ranks."""
        gather, rows = self.comm.tp_gather, st["encoder_rows"]
        return gather(h).index_select(0, rows), gather(mix).index_select(0, rows)

    def _layers(self, Ws, h, mix, st, records, keys, mask, tag, pages, pieces, capture=False):
        """Four layers; the first one selects the context rows for all. Layer 20 searches all keys and also gives the
        blocks of keys that the later layers search (``mask``). capture: also the inputs of the last three, averaged over
        the residual streams, which the draft layers read."""
        k, comm, t, R = self.k, self.comm, self.t, h.shape[0]
        cos, sin = st["cos_comp"], st["sin_comp"]
        windows, hidden, context = [], [], None
        for j, W in enumerate(Ws):
            if capture and j:
                hidden.append(h.float().mean(1).to(torch.bfloat16))
            x, mix, post, comb = front(k, W, "attn", h, mix)
            qr, kv = k.attn_front(x, W, cos, sin)
            kv = k.gather_kv(kv)
            window = torch.cat([torch.zeros(L.WIN, L.KV_W, dtype=kv.dtype, device=kv.device), kv])
            q = queries(k, comm, W, qr, t * R)
            if context is None:
                iq, w = k.index_front(qr, x, W, cos, sin)
                bound, end = st["keys_visible"], st["context_end"]
                if mask is None:
                    found, mask = k.tail_search(iq, keys, w, bound, end, tag)
                else:
                    found = k.tail_search_masked(iq, keys, w, bound, mask, end, tag)
                context = L.selected_rows(found, pages, pieces, L.WIN_SUB)
            rows = torch.cat([st["window_rows"], context], 1)
            o = k.attention(q, window, records, rows, W["attn_sink"], SCALE, cos, sin)
            h = k.hc_post(outputs(k, comm, W, o, t * 16), h, post, comb)
            windows.append(window.index_select(0, L.WIN + st["last_rows"]))
            h, mix = ffn(k, comm, W, self.cfg, h, mix, st)
        out = (h, mix, mask, windows)
        return (*out, torch.cat(hidden, -1)) if capture else out

    def _finish(self, Wd, head, norm, h, mix, hidden, st, target_windows):
        """Logits of the last position, by vocabulary part, the draft layers' window KV and the target's, stacked."""
        comm, k, R = self.comm, self.k, h.shape[0]
        x = comm.world_gather(ops.hc_pre(h, mix).index_select(0, st["last_row"])).index_select(0, st["last_owner"])
        logits = comm.world_gather(ops.rms_norm(x, norm).float() @ head.t())
        x = comm.tp_gather(hidden)
        x = comm.tp_gather((k.act_quant(x) @ Wd["main_proj"]).to(torch.bfloat16), 1)
        x = ops.rms_norm(x, Wd["main_norm"])[self.t * R : (self.t + 1) * R]
        windows = []
        for j in range(3):
            kv = ops.rms_norm((k.act_quant(x) @ Wd[f"wkv{j}"]).to(torch.bfloat16), Wd[f"kv_norm{j}"])
            kv = act_quant_fq(ops.rope(kv, st["cos_base"], st["sin_base"]))
            windows.append(k.gather_kv(kv).index_select(0, st["last_rows"]))
        return logits, torch.stack(windows), torch.stack(target_windows)

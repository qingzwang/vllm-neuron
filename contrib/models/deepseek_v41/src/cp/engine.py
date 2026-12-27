# SPDX-License-Identifier: Apache-2.0
"""The prefill engine: a prompt's chunks on all 64 ranks (tensor parallel over a chip, context parallel over the 16
chips), into page stores that the decode slots are filled from.

Every chunk runs the encoder (encoder.py) and writes the KV of its positions into the stores. The last chunk of a prompt
also runs the decoder tail (tail.py), whose logits give the first token. Programs exist for a few chunk sizes and one
context size, the longest; only the live 16K pieces of the context are gathered and searched."""

from __future__ import annotations

import time

import numpy as np
import torch

from deepseek_v41_neuron import checkpoint, sharing
from deepseek_v41_neuron.cp import inputs, layout as L
from deepseek_v41_neuron.cp.encoder import Encoder
from deepseek_v41_neuron.cp.layer import Comm
from deepseek_v41_neuron.cp.tail import Tail
from deepseek_v41_neuron.gk.kvstage import context_layout
from deepseek_v41_neuron.gk.sampling import Sampling, draw
from deepseek_v41_neuron.pf import ops, weights
from deepseek_v41_neuron.pf.kernels import Kernels
from deepseek_v41_neuron.pf.programs import Programs

CHUNKS = (4096, 8192, 16384)  # rows of an encoder call
LAST_CHUNKS = (1024, 2048, *CHUNKS)  # of a prompt's last one
PIECE = 16384  # context positions gathered or skipped together
CHECK_EVERY = 256  # prompts between two reads of the encoder's counters, which wait for the device


def _context_buffers(kv_stage: torch.Tensor, positions: int) -> dict:
    """The gathered context as views of the decode's hand-off buffer: a prefill call and a hand-off never overlap."""
    row, code, half = torch.bfloat16, torch.float8_e4m3fn, positions // 2
    shapes = {
        "comp1": (row, (positions, L.RECORD_W)),
        "comp2": (row, (half, L.RECORD_W)),
        "tiles1": (row, (positions // L.BLOCK, L.KEY_W * L.BLOCK)),
        "tiles2": (row, (half // L.GROUPS, L.KEY_W * L.GROUPS)),
        "keys1": (code, (positions, L.IDX_W)),
        "keys2": (code, (half, L.IDX_W)),
    }
    out = {}
    for name, (offset, size, count) in context_layout(positions)[0].items():
        dtype, shape = shapes[name]
        out[name] = kv_stage[offset : offset + size * count].view(dtype).view(*shape)
    return out


class PrefillEngine:
    def __init__(self, dist, context: int, core, log):
        """context: the longest prompt, a multiple of 16384; core: the decode engine, whose weights are shared."""
        self.dist, self.rank, self.dev, self.log = dist, dist.rank, dist.dev, log
        self.pages = 0
        self.stores: dict[str, torch.Tensor] = {}
        self.ids: dict[str, np.ndarray] = {}  # request -> its tokens so far, between two chunks
        self.results: dict[str, dict] = {}  # finished request -> what its hand-off needs besides the stores
        self.finished = 0
        self.context = context
        self.ctx_pages, self.pieces = context // L.GRANULE, context // PIECE
        cfg, t = checkpoint.config(), self.rank % L.TP
        layers = []
        for layer in range(40):
            W = sharing.fp8(weights.layer(layer, t))
            layers.append({n: w.to(self.dev) for n, w in W.items()} | sharing.layer(core, layer))
        draft = {n: w.to(self.dev) for n, w in weights.draft(t).items()}
        rows = cfg["vocab_size"] // L.WORLD
        head = checkpoint.linear("head", slice(self.rank * rows, (self.rank + 1) * rows)).to(self.dev)
        norm = checkpoint.fp32("norm.weight").to(self.dev)
        self.rope = ops.rope_tables(cfg, context + 4096)
        programs, kernels, comm = Programs(dist, log), Kernels(), Comm(dist.tp_pg, dist.world_pg)
        buffers = _context_buffers(core.resident["kv_stage"], context)
        self.encoder = Encoder(programs, kernels, comm, cfg, layers, self.rank, self.dev,
                               core.resident["embed_shard"], sharing.engram(core), buffers)
        self.tail = Tail(programs, kernels, comm, cfg, layers, draft, head, norm, t, buffers)

    def build_stores(self, pages: int) -> None:
        """Allocate the stores: ``pages`` pages of 512 positions; page 0 takes the rows of padding positions."""
        self.pages = pages
        self.stores = {
            name: torch.zeros(rows, width, dtype=torch.bfloat16, device=self.dev)
            for name, (rows, width) in L.store_shapes(pages).items()
        }

    def forget(self, key) -> None:
        self.ids.pop(key, None)
        self.results.pop(key, None)

    def calls(self, start: int, end: int, last: bool) -> list:
        """[(first position, rows)] of the encoder calls for [start, end). The last call of a prompt holds the tail's
        rows, which may begin before ``start``: rows before it are computed again, and not written."""
        limit = self.context
        out, s, stop = [], start, end
        if last:
            first = inputs.tail_first(end)
            stop = min(first // L.GRANULE * L.GRANULE, max(start, -(-end // L.GRANULE) * L.GRANULE - CHUNKS[-1]))
            stop = max(0, stop)
            need = max(end, first + inputs.TAIL_ROWS) - stop
            final = next(n for n in LAST_CHUNKS if need <= n)
            stop = min(stop, limit - final)  # no padding past the context
            s = min(start, stop)
        while s < stop:
            e = min(s + CHUNKS[-1], stop)
            rows = next(n for n in CHUNKS if e - s <= n)
            out.append((min(s, limit - rows), rows))
            s = e
        if last:
            out.append((stop, final))
        return out

    def prefill(self, key, ids: np.ndarray, start: int, end: int, table, last: bool, sampling: Sampling = Sampling()) -> int | None:
        """Positions [start, end) of a request; ``ids``: its tokens [0, end), ``table``: its pages. Every rank calls with
        the same arguments. On rank 0 the first token, after the last chunk."""
        if start % L.GRANULE:
            raise ValueError(f"a chunk starts at a multiple of {L.GRANULE}, got {start}")
        table = torch.as_tensor(np.asarray(table), dtype=torch.int64)
        # uploaded before the first launch: a copy after it would wait for the device
        window = self._upload(inputs.window_head(self.rank, end, table)) if last else None
        for first, rows in self.calls(start, end, last):
            st = inputs.encoder(self.rank, ids, first, rows, end, self.rope, table, ctx_pages=self.ctx_pages,
                                pieces=self.pieces, write_from=start)
            h, mix, carry = self.encoder.run(self.stores, self._upload(st), rows, self.ctx_pages, self.pieces)
        if not last:
            return None
        head = self.tail.window_head(self.stores, window)  # before the tail: a launch after it would come late
        st = inputs.tail(self.rank, end, self.rope, table, start=first, ctx_pages=self.ctx_pages, pieces=self.pieces)
        out = self.tail.run(self.stores, self._upload(st), rows, h, mix, self.ctx_pages, self.pieces)
        self.results[key] = {
            "win_head": head,
            "win_tail": out["win_tail"],
            "dspark_win": out["dspark_win"],
            "carry_r2": carry,
        }
        self.finished += 1
        if self.finished % CHECK_EVERY == 0:
            self.encoder.check()
        return draw(out["logits"].cpu().reshape(-1), sampling, end) if self.rank == 0 else None

    def _upload(self, tensors: dict) -> dict:
        return {name: x.to(self.dev) for name, x in tensors.items()}

    def warm_up(self) -> None:
        """Compile and load every program: prompts that reach every chunk size, with and without earlier chunks."""
        rng = np.random.default_rng(0)
        for n in (300, 1500, 3000, 6000, 17384, 20000, 22000, 40000):
            if n > min(self.context, (self.pages - 1) * L.GRANULE):
                continue
            t0 = time.time()
            ids, table = rng.integers(1000, 100000, size=n), 1 + np.arange(-(-n // L.GRANULE))
            for start in range(0, n, CHUNKS[-1]):
                end = min(start + CHUNKS[-1], n)
                self.prefill("warm-up", ids[:end], start, end, table, end == n)
            self.forget("warm-up")
            self.log("prefill warm-up: %d tokens in %.1f s", n, time.time() - t0)


# SPDX-License-Identifier: Apache-2.0
"""Moves the KV of a finished prompt from the prefill's stores, spread over all ranks, into the decode slot of one chip."""

from __future__ import annotations

import numpy as np
import torch

from . import compat
from .cp import layout as L
from .gk.kvstage import PIECE, stage_layout
from .handoff_kernel import handoff_kernel

PAGES = PIECE // L.GRANULE  # pages of a program call
# The staged regions: positions of an item, and the program of the rank's core pair that moves it
REGIONS = {"cmp1": (8, 0), "cmp2_0": (8, 1), "cmp2_1": (8, 1), "cmp2_2": (8, 1), "idx1": (32, 0), "idx2_0": (32, 0),
           "idx2_1": (32, 0), "idx2_2": (32, 0)}  # fmt: skip
RINGS = {"win_head": (20, 136), "win_tail": (20, 128), "dspark_win": (3, 128)}  # layers, positions


class HandOff:
    """Every rank makes the same calls."""

    def __init__(self, core, prefill):
        self.core, self.prefill = core, prefill
        self.stage = core.resident["kv_stage"]
        self.window = core.stage_positions
        self.layout = stage_layout(self.window)[0]
        self.sources = [prefill.stores[name] for name in REGIONS]
        pages, regions, column = prefill.pages, [], 0
        for (name, (_, program)), store in zip(REGIONS.items(), self.sources):
            width = store.numel() // pages  # 16-bit words of a page
            if 2 * width != self.layout[name][1]:
                raise RuntimeError(f"a page of {name} has {2 * width} bytes, an item of the stage {self.layout[name][1]}")
            regions.append((column, width, name.startswith("idx"), program))
            column += width
        kernel = compat.wrap_nki(handoff_kernel)
        regions, world = tuple(regions), (tuple(range(L.WORLD)),)

        def gather(*args):
            *stores, table, offsets, stage = args
            own = torch.cat([s.reshape(pages, -1).index_select(0, table) for s in stores], 1).contiguous()
            return kernel(own, offsets, stage, world_cells=world, regions=regions, tp=L.TP)

        self.gather = compat.compile_program(gather)
        self.land = compat.compile_program(_land)
        self.table = torch.zeros(PAGES, dtype=torch.int64, device=self.stage.device)
        self.offsets = torch.zeros(1, len(REGIONS), dtype=torch.int32, device=self.stage.device)

    def warm_up(self) -> None:
        self._gather(np.zeros(PAGES, np.int64), 0, PIECE, 0)
        self._land({n: torch.zeros(layers, rows, 512, dtype=torch.bfloat16, device=self.stage.device)
                    for n, (layers, rows) in RINGS.items()}, 1)
        compat.synchronize()

    def run(self, key, slot: int, end: int, reused: int, table) -> np.ndarray:
        """Positions [reused, end) of request ``key`` -> the slot's caches, ``table``: its pages. The slot holds the KV
        of the positions before. Returns the compressor's carry [3, 1, 1024]."""
        table = np.asarray(table, np.int64)
        for base in range(reused // PIECE * PIECE, end, self.window):
            last = min(end, base + self.window)
            self._gather(table, base, last, base)
            self.core.convert(slot, max(reused, base), last, base)
        small = self.prefill.results[key]
        if self.core.slot_id == slot:
            self._land(small, end)
        return small["carry_r2"].float().cpu().numpy().reshape(3, 1, 1024)

    def _gather(self, table: np.ndarray, first: int, end: int, base: int) -> None:
        """The records of [first, end) -> the stage, whose window starts at ``base``."""
        for start in range(first, end, PIECE):
            compat.synchronize()  # the inputs are rewritten
            pages = np.zeros(PAGES, np.int64)  # page 0 past the request's
            own = table[start // L.GRANULE :][:PAGES]
            pages[: len(own)] = own
            offsets = [(self.layout[n][0] + (start - base) // positions * self.layout[n][1]) // 64
                       for n, (positions, _) in REGIONS.items()]
            self.table.copy_(torch.from_numpy(pages))
            self.offsets.copy_(torch.tensor([offsets], dtype=torch.int32))
            self.gather(*self.sources, self.table, self.offsets, self.stage)

    def _land(self, small: dict, end: int) -> None:
        """The windows -> the ring caches of the target (136 slots) and the drafter (128). A window of W positions holds
        max(0, end - W) .. end - 1 from row 0."""
        args = []
        for name, slots in (("win_head", 136), ("win_tail", 136), ("dspark_win", 128)):
            width = small[name].shape[1]
            position = torch.arange(max(0, end - width), end)
            take, live = torch.zeros(136, dtype=torch.int64), torch.zeros(1, 136, 1, dtype=torch.bool)
            take[position % slots] = position - position[0]
            live[:, position % slots] = True
            args += [small[name], take.to(self.stage.device), live.to(self.stage.device)]
        self.land(*args, self.core.resident["win_cache"], self.core.resident["dwin_cache"])


def _land(head, head_take, head_live, tail, tail_take, tail_live, draft, draft_take, draft_live, target, drafter):
    def ring(x, take, live):
        return torch.where(live, x.index_select(1, take), torch.zeros((), dtype=x.dtype, device=x.device))

    target.copy_(torch.cat([ring(head, head_take, head_live), ring(tail, tail_take, tail_live)]))
    drafter.copy_(ring(draft, draft_take, draft_live))
    return target[:1, :1, :1].clone()

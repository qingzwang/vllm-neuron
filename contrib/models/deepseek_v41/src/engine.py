# SPDX-License-Identifier: Apache-2.0
"""One rank's engine: speculative decoding of up to 16 requests (slot = chip) and prefill on all 64 ranks.

Both use the same device tensors (``sharing.py``). The KV of a prompt is first written to a pool of 512-token pages,
shared by requests with the same prefix, and copied to the request's slot after its last prefill call (``handoff.py``).
The KV of generated tokens exists only in the slot. Every rank makes the same calls in the same order.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from . import compat
from .cp.engine import PrefillEngine
from .cp.layout import store_shapes
from .gk.decode import DecodeCore
from .gk.sampling import Sampling
from .handoff import HandOff
from .pf.dist import Dist

logger = logging.getLogger(__name__)

SLOTS = 16
PAGE = 512  # tokens of a pool page (the vLLM block size)
CHUNK = 16384  # tokens of a prefill call
CONTEXT = 1 << 20
SLOT_MARGIN = 24  # positions a slot keeps free: a step writes 8 rows past the last one
MIN_REUSE = 1024  # common tokens below which a slot's old KV is not the same conversation


@dataclass
class _Request:
    slot: int
    reused: int  # leading tokens whose KV the slot still holds
    ids: list = field(default_factory=list)  # tokens in the slot (set at admission)
    admitted: bool = False


class Engine:
    def __init__(self, rank: int, group, device, context: int, synthetic_length: float = 0.0):
        """context: positions of a slot. synthetic_length: a mean acceptance length to imitate, for benchmarks."""
        if context != CONTEXT:
            raise ValueError(f"a slot has {CONTEXT} positions, not {context}")  # the kernels are written for it
        self.rank, self.group, self.context = rank, group, context
        self.core = DecodeCore(rank, context, synthetic_length, device, group)
        self.requests: dict[str, _Request] = {}
        self.retained: dict[int, np.ndarray] = {}  # slot -> tokens whose KV it holds
        self.last_used = dict.fromkeys(range(SLOTS), 0)
        self.clock = 0
        self.prefill_done = None  # completion of the newest program that writes the pool

    # --- start-up
    def load(self) -> None:
        t0 = time.time()
        for wave in range(2):  # a rank's host copy is its whole weight set
            if self.rank % 2 == wave:
                self.core.load()
            compat.barrier(self.group)
        self._log("decode weights loaded in %.0f s", time.time() - t0)
        t0 = time.time()
        self.prefiller = PrefillEngine(Dist(self.core.dev), self.context, self.core, self._log)
        compat.barrier(self.group)
        self._log("prefill weights loaded in %.0f s, %.2f GiB a core", time.time() - t0, compat.memory_used() / 2**30)

    @staticmethod
    def page_bytes() -> int:
        """Bytes of a pool page on this rank."""
        return sum(rows * width * 2 for rows, width in store_shapes(1).values())

    def pool_regions(self) -> list[torch.Tensor]:
        """The pool as int8 [pages, bytes] views of its tensors."""
        out = []
        for t in self.prefiller.stores.values():
            size = t.numel() * t.element_size() // self.prefiller.pages
            view = torch.tensor([], dtype=torch.int8, device=t.device)
            out.append(view.set_(t.untyped_storage(), 0, (self.prefiller.pages, size), (size, 1)))
        return out

    def wait_for_prefill(self) -> None:
        if self.prefill_done is not None:
            self.prefill_done.synchronize()

    def allocate_pool(self, pages: int) -> None:
        """``pages`` pages; page 0 is padding, like vLLM's null block."""
        self.prefiller.build_stores(pages)

    def warm_up(self) -> None:
        t0 = time.time()
        with compat.compile_scope(compat.DECODE_COMPILER_ARGS):
            self.core.warm_up()
        compat.barrier(self.group)
        self._log("decode programs ready in %.0f s", time.time() - t0)
        t0 = time.time()
        self.prefiller.warm_up()
        with self.prefiller.dist.scope():
            self.handoff = HandOff(self.core, self.prefiller)
            self.handoff.warm_up()
        compat.barrier(self.group)
        self._log("prefill programs ready in %.0f s, %.2f GiB a core", time.time() - t0, compat.memory_used() / 2**30)

    # --- serving
    def prefill(self, rid: str, ids: np.ndarray, start: int, end: int, pages, sampling: Sampling) -> int | None:
        """Tokens [start, end) of ``ids``; ``pages`` cover [0, end). The first token if ``end`` is the prompt's end."""
        if rid not in self.requests:
            self.requests[rid] = self._plan(ids)
        last = end == len(ids)
        token = self.prefiller.prefill(rid, ids[:end], start, end, pages, last, sampling)
        self.prefill_done = compat.record_event()
        if not last:
            return None
        r = self.requests[rid]
        head = torch.tensor([token or 0, r.slot, r.reused], dtype=torch.int64)
        torch.distributed.broadcast(head, src=0, group=self.group)
        token, slot, reused = head.tolist()
        if (slot, reused) != (r.slot, r.reused):
            raise RuntimeError(f"rank {self.rank} planned slot {r.slot} (reuse {r.reused}), rank 0 slot {slot} ({reused})")
        self._admit(rid, ids, pages, token, sampling)
        return token

    def decode(self) -> dict[str, list[int]]:
        """One step of every admitted request: its accepted drafts and one more token."""
        hold = {r.slot for r in self.requests.values() if r.admitted and self._full(r.slot)}
        committed = self.core.step(hold)
        out = {}
        for rid, r in self.requests.items():
            if r.admitted:
                tokens = committed.get(r.slot, [])
                r.ids.extend(tokens)
                out[rid] = tokens
        return out

    def release(self, rid: str) -> None:
        r = self.requests.pop(rid, None)
        if r is None:
            return
        self.clock += 1
        self.last_used[r.slot] = self.clock
        if r.admitted:
            # An idle slot writes nothing, so the next turn of the conversation can reuse its KV
            self.retained[r.slot] = np.asarray(r.ids[: self.core.slots[r.slot].pos], dtype=np.int64)
            self.core.release(r.slot)
        else:
            self.prefiller.forget(rid)

    # --- slots
    def _plan(self, ids: np.ndarray) -> _Request:
        if len(ids) + SLOT_MARGIN >= self.context:
            raise ValueError(f"a prompt of {len(ids)} tokens does not fit a slot of {self.context} positions")
        busy = {r.slot for r in self.requests.values()}
        best = None
        for slot in range(SLOTS):
            if slot in busy:
                continue
            match = 0
            old = self.retained.get(slot)
            if old is not None:
                n = min(len(old), len(ids))
                differ = np.flatnonzero(old[:n] != ids[:n])
                match = int(differ[0]) if differ.size else n
                if match < MIN_REUSE:
                    match = 0
            key = (match, -self.last_used[slot])
            if best is None or key > best[0]:
                best = (key, slot, match)
        if best is None:
            raise RuntimeError(f"no free slot: at most {SLOTS} requests")
        _, slot, match = best
        reused = min(match, len(ids) - 1) // PAGE * PAGE
        self.retained[slot] = np.asarray(ids[:reused])
        return _Request(slot, reused)

    def _full(self, slot: int) -> bool:
        return self.core.slots[slot].pos + SLOT_MARGIN >= self.context

    def _admit(self, rid: str, ids: np.ndarray, pages, token: int, sampling: Sampling) -> None:
        r, prompt = self.requests[rid], ids.tolist()
        self.core.finish_drafts()
        carry = self.handoff.run(rid, r.slot, len(prompt), r.reused, pages)
        self.core.admit(r.slot, prompt, sampling, token, carry)
        self.prefiller.forget(rid)
        r.ids, r.admitted = [*prompt, token], True
        compat.barrier(self.group)

    def _log(self, message, *args) -> None:
        if self.rank == 0:
            logger.info(message, *args)

# SPDX-License-Identifier: Apache-2.0
"""One rank's speculative decoder: the target program (dsv41_gk.py) and the DSpark drafter (dspark.py) for 16 slots.

A step, for all slots at once (idle slots run padding rows that write nothing):
  1. target: rows [last token, 5 drafts, 2 padding] of each slot -> a token for each row
  2. accept the leading drafts that equal the target's token of the row before them; the accepted drafts and one more
     token are committed, and the KV of their rows stays
  3. drafter: from the kept rows' hidden states and the newest token -> the next 5 drafts
Every rank does the same bookkeeping for all slots, with rank 0's copy of the tokens and drafts, so the ranks cannot
diverge.

With a synthetic acceptance length (a benchmark of a fixed length instead of the drafter's own) the number of accepted
drafts is known before the step has run. The next step is then launched before this one is read (depth 2): the device
takes its tokens, drafts and compressor carry from this step's output buffers, of which there are two of each. When a
launch is planned, at most one launch is unread."""

from __future__ import annotations

import dataclasses
import inspect
import logging
import os
import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .. import compat
from . import host, weights
from . import sampling as smp
from .dspark import dsv41_dspark_kernel
from .dsv41_gk import dsv41_decode_giga_kernel_trn2
from .kv_convert import kv_convert
from .kvstage import stage_window
from .program import program

logger = logging.getLogger(__name__)

RANKS, SLOTS, ROWS, DRAFTS, H = 64, 16, 8, 5, 5120
LIVE_ROWS = 1 + DRAFTS
VOCAB = 129280
NOISE_TOKEN = 128799  # the draft block's unknown positions
PAD_TOKEN = 2
OOB = host.OOB  # a cache slot that is not written
WINDOW = 128
# An idle slot's rows are placed here: near position 0 most of their key selections are empty and read the one null row,
# and thousands of reads of one HBM row keep the chip's DMA busy (1.7 ms a step with 8 idle slots)
IDLE_POSITION = 4088
# Target programs: (requests, expert slots a chip evaluates in its static loop). A slot costs a layer 17 us, used or not,
# an active expert beyond the slots about 50 us. Both depend on the traffic
EXPERT_SLOTS = ((4, 7), (8, 10), (10, 12), (SLOTS, 14))


@dataclass
class Slot:
    active: bool = False
    pos: int = 0  # position of ``last``
    last: int = 0  # the newest token; its row has not run
    drafts: list = field(default_factory=list)
    tail: list = field(default_factory=lambda: [PAD_TOKEN] * 3)  # the tokens at pos - 3 .. pos - 1
    sampling: smp.Sampling = field(default_factory=smp.Sampling)
    noise_seed: int = 0
    filtered: bool = False  # sampled on the host (top-k, top-p, min-p)
    prompt: list = field(default_factory=list)  # tokens still to run through the target (admitted without a hand-off)
    launch: int = -1  # the launch of the last commit, and the rows it kept: row kept - 1 of its states is the carry
    kept: int = 1
    carry: np.ndarray | None = None  # the carry, if the host has it

    def rows(self) -> tuple[list, int]:
        """The slot's 8 rows, and how many hold tokens."""
        rows = self.prompt[:LIVE_ROWS] if self.prompt else [self.last, *self.drafts]
        return rows + [rows[-1]] * (ROWS - len(rows)), len(rows)


@dataclass
class _SlotRun:
    """What a launch runs for a slot."""

    generation: int
    pos: int
    rows: int
    prompt: bool
    held: bool
    accept: int | None = None  # None: known after the readback
    kept: int = 0
    token_row: int = 0  # the row whose token is the new one


@dataclass
class _Launch:
    n: int
    slots: dict
    inputs: dict
    live: int
    outs: tuple = ()
    drafts: torch.Tensor | None = None
    event: compat.Event | None = None


class _PackedInput:
    """A program's small host inputs as one uint8 upload; the kernel reads typed views of it (program.program)."""

    def __init__(self, name: str, example: dict, device):
        self.name, self.layout, offset = name, [], 0
        for key, a in example.items():
            self.layout.append((key, offset, a.nbytes, a.shape, a.dtype.name))
            offset += -(-a.nbytes // 64) * 64
        self.host = [np.zeros(offset, np.uint8) for _ in range(2)]
        self.ring = compat.UploadRing((offset,), torch.uint8, device)
        self.used = self.ring.used

    def put(self, n: int, values: dict) -> torch.Tensor:
        buf = self.host[n & 1]
        for key, offset, size, shape, dtype in self.layout:
            a = np.ascontiguousarray(values[key])
            if a.shape != shape or a.dtype.name != dtype:
                raise ValueError(f"{self.name}.{key}: {a.dtype} {a.shape}, compiled for {dtype} {shape}")
            buf[offset : offset + size] = a.view(np.uint8).reshape(-1)
        return self.ring.put(torch.from_numpy(buf))


class _RankZero:
    """Rank 0's copy of an int64 array on every rank, through shared memory: 4 records of [launch, values]. Rank 0
    rewrites a record 4 launches later, and every rank has read launch n when it launches n + 2."""

    KEEP = 4

    def __init__(self, what: str, size: int, rank: int, group):
        from multiprocessing import shared_memory

        self.what, self.rank, self.warnings = what, rank, 0
        name, shape = f"dsv41_{what}_{os.getppid()}", (self.KEEP, 1 + size)
        if rank == 0:
            try:
                old = shared_memory.SharedMemory(name=name)
                old.close()
                old.unlink()
            except FileNotFoundError:
                pass
            self.memory = shared_memory.SharedMemory(name=name, create=True, size=8 * shape[0] * shape[1])
            np.ndarray(shape, np.int64, buffer=self.memory.buf)[:] = -1
            compat.barrier(group)
        else:
            compat.barrier(group)
            self.memory = shared_memory.SharedMemory(name=name)
        self.records = np.ndarray(shape, np.int64, buffer=self.memory.buf)
        compat.barrier(group)
        if rank == 0:
            self.memory.unlink()  # every rank is attached: the name is not needed any more

    def share(self, n: int, own: np.ndarray, replaced=()) -> np.ndarray:
        """``replaced``: rows that rank 0 sampled itself, where the other ranks' values mean nothing."""
        record = self.records[n % self.KEEP]
        if self.rank == 0:
            record[1:] = own.reshape(-1)
            record[0] = n
            return own
        while record[0] != n:
            time.sleep(0)
        first = record[1:].copy().reshape(own.shape)
        differ = first != own
        differ[list(replaced)] = False
        if differ.any() and self.warnings < 20:
            self.warnings += 1
            logger.warning("rank %d's %s of launch %d differ from rank 0's at %s; rank 0's are used", self.rank,
                           self.what, n, np.argwhere(differ)[:8].tolist())
        return first


def synthetic_accept(length: float, n: int, slot: int) -> int:
    """Accepted drafts of launch n for a mean acceptance length (which counts the bonus token): floor(length - 1), and one
    more with the fraction as its probability. The same on every rank."""
    mean = min(max(length - 1.0, 0.0), float(DRAFTS))
    accept = int(mean)
    return accept + (accept < DRAFTS and random.Random(n * 64 + slot).random() < mean - accept)


def _block_slots() -> np.ndarray:
    rows = np.arange(ROWS)
    return np.where(rows < DRAFTS, WINDOW + rows, OOB).astype(np.int32).reshape(ROWS, 1)


class DecodeCore:
    def __init__(self, rank: int, context: int, synthetic_length: float = 0.0, device=None, group=None):
        self.rank, self.slot_id, self.context = rank, rank // 4, context
        self.synthetic_length = synthetic_length
        self.depth = 2 if synthetic_length > 0 else 1
        self.dev, self.group = device, group
        self.slots = [Slot() for _ in range(SLOTS)]
        self.generation = [0] * SLOTS  # changes when a slot is admitted or released
        self.resident: dict[str, torch.Tensor] = {}
        self.stage_positions = stage_window(context)[0]  # positions of a hand-off that kv_stage holds
        self.n = 0  # launches
        self.in_flight: list[_Launch] = []  # launched and unread, oldest first (depth 2)
        self.undrafted: _Launch | None = None  # its drafts are unread (depth 1)
        self.targets, self.warm = {}, set()
        self.bad_positions = 0
        self.warned_filter = False

    # --- start-up
    def load(self) -> None:
        self.resident = weights.buffers(self.context, self.dev)
        for part in (weights.target, weights.drafter):
            self.resident |= {name: t.contiguous().to(self.dev) for name, t in part(self.rank).items()}

    def compile(self) -> None:
        self.shared_tokens = _RankZero("tokens", SLOTS * ROWS, self.rank, self.group)
        self.shared_drafts = _RankZero("drafts", SLOTS * DRAFTS, self.rank, self.group)
        r = self.resident
        self.rings = {name: (r[name], torch.zeros_like(r[name])) for name in ("io_tokens", "io_state", "io_drafts")}
        idle = self._plan(0, frozenset())
        self.target_input = _PackedInput("target", idle.inputs, self.dev)
        self.drafter_input = _PackedInput("drafter", self._drafter_inputs(idle), self.dev)
        self.constants = dict(q_in_chip=self.rank % 4, eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20, ep_size=RANKS,
                              tp_size=RANKS, routed_scaling_factor=1.5, swiglu_limit=10.0, vocab_size=VOCAB)
        self.target_args = self._resident_args(dsv41_decode_giga_kernel_trn2)
        self.drafter_args = self._resident_args(dsv41_dspark_kernel)
        names = [self.drafter_input.name, "main_hidden", "target_tokens", *self.drafter_args]
        self.drafter = program(dsv41_dspark_kernel, names, dict(self.constants, top_k=3), self.drafter_input)
        self.converter = program(kv_convert, ["kv_stage", "comp_r1", "comp_r2", "idxk_r1", "idxk_r2", "bounds"],
                                         dict(context=self.context, window=self.stage_positions), groups=False)
        self._convert(0, 0, 0)

    def _resident_args(self, kernel) -> list[str]:
        return [name for name in inspect.signature(kernel).parameters if self._tensor_name(kernel, name) in self.resident]

    @staticmethod
    def _tensor_name(kernel, name: str) -> str:
        """The drafter's MoE weights are kept beside the target's."""
        return f"d{name}" if kernel is dsv41_dspark_kernel and name in weights.DRAFTER_MOE else name

    def _target(self, live: int):
        """The target program for this many live rows, the same choice on every rank. A step without any runs a program
        that has not run yet, so the first steps of a server compile and load them all."""
        if live:
            v = next(i for i, (requests, _) in enumerate(EXPERT_SLOTS) if live <= requests * LIVE_ROWS)
        else:
            v = next((i for i in range(len(EXPERT_SLOTS)) if i not in self.warm), 0)
        self.warm.add(v)
        if v not in self.targets:
            names = [self.target_input.name, *self.target_args, "prev_tokens", "prev_state", "prev_drafts"]
            constants = dict(self.constants, top_k=6, num_layers=40, expert_slots=EXPERT_SLOTS[v][1])
            self.targets[v] = program(dsv41_decode_giga_kernel_trn2, names, constants, self.target_input)
        return self.targets[v]

    def warm_up(self) -> None:
        self.compile()
        for _ in EXPERT_SLOTS:
            self.step()

    # --- slots. Every rank makes the same calls
    def convert(self, slot: int, first: int, end: int, base: int) -> None:
        """Hand-off records of positions [first, end) in kv_stage, whose window starts at ``base`` -> the slot's caches."""
        if slot == self.slot_id and first < end:
            self._convert(first, end, base)
            compat.synchronize()

    def _convert(self, first: int, end: int, base: int) -> None:
        if not (base % 16384 == 0 and base <= first <= end <= base + self.stage_positions):
            raise ValueError(f"positions [{first}, {end}) are not in the staged window at {base}")
        bounds = [first, end, first // 2, end // 2, base, base // 2, base // 32, 0]
        r = self.resident
        self.converter(r["kv_stage"], r["comp_r1"], r["comp_r2"], r["idxk_r1"], r["idxk_r2"],
                       torch.tensor([bounds], dtype=torch.int32).to(self.dev))

    def admit(self, slot: int, prompt: list, sampling: smp.Sampling, first_token: int | None = None,
              carry: np.ndarray | None = None) -> None:
        """Start a request whose caches the hand-off has filled. Without a first token (tests) the prompt itself runs
        through the target, 6 tokens a step."""
        self.finish_drafts()
        if self.slots[slot].active:
            raise RuntimeError(f"slot {slot} is in use")
        filtered = sampling.filtered
        if filtered and self.depth > 1:  # needs the logits on the host before the next step
            filtered = False
            if not self.warned_filter and self.rank == 0:
                logger.warning("top_k, top_p and min_p are ignored with a synthetic acceptance length")
            self.warned_filter = True
        s = Slot(active=True, sampling=sampling, noise_seed=smp.fold_seed(sampling.seed), filtered=filtered)
        if first_token is None:
            s.last, s.prompt, s.carry = prompt[0], list(prompt), np.zeros((3, 1, 1024), np.float32)
        else:
            s.pos, s.last, s.carry = len(prompt), first_token, np.asarray(carry, np.float32).reshape(3, 1, 1024)
            s.tail = ([PAD_TOKEN] * 3 + [int(x) for x in prompt[-3:]])[-3:]
        self.slots[slot] = s
        self.generation[slot] += 1

    def release(self, slot: int) -> None:
        """The slot keeps its caches until the next admission."""
        self.finish_drafts()
        for launch in reversed(self.in_flight):  # nothing else may touch the caches while its rows run
            run = launch.slots.get(slot)
            if run is not None and run.generation == self.generation[slot]:
                launch.event.synchronize()
                break
        self.slots[slot] = Slot()
        self.generation[slot] += 1

    # --- a step
    def step(self, hold=()) -> dict[int, list[int]]:
        """The tokens committed for each slot. Slots in ``hold`` run their rows and commit nothing."""
        hold = frozenset(hold)
        committed: dict[int, list[int]] = {}
        if self.depth == 1:
            self.finish_drafts()
            self._park_carry(hold)
            launch = self._launch_target(hold)
            self._commit(launch, self._read_tokens(launch), committed)
            self._launch_drafter(launch)
            self.undrafted = launch
            return committed
        served: set[int] = set()
        need = {i for i, s in enumerate(self.slots) if s.active and i not in hold}
        if hold:
            ran = self._drain(committed, served, hold)
            if not ran or not need <= served:
                self._launch(hold)
                self._drain(committed, served, hold)
            return committed
        while True:  # twice when a slot was admitted after the launch in flight
            while len(self.in_flight) < self.depth:
                self._launch(hold)
            self._read(committed, served)
            if need <= served:
                return committed

    def _launch(self, hold: frozenset) -> None:
        launch = self._launch_target(hold)
        self._launch_drafter(launch)
        self.in_flight.append(launch)

    def _read(self, committed: dict, served: set) -> None:
        launch = self.in_flight.pop(0)
        tokens, drafts = self._read_tokens(launch), self._read_drafts(launch)
        served.update(self._commit(launch, tokens, committed))
        self._take_drafts(launch, drafts)

    def _drain(self, committed: dict, served: set, hold: frozenset) -> bool:
        ran = bool(self.in_flight)
        while self.in_flight:
            self._read(committed, served)
        self._park_carry(hold)
        return ran

    def finish_drafts(self) -> None:
        """Depth 1: the drafts are read as late as possible, so the host's work between two steps runs under the
        drafter."""
        launch, self.undrafted = self.undrafted, None
        if launch is not None:
            self._take_drafts(launch, self._read_drafts(launch))

    def _park_carry(self, hold: frozenset) -> None:
        """A held slot's carry comes to the host: the launches that run it rewrite the states."""
        s = self.slots[self.slot_id]
        if s.active and self.slot_id in hold and s.carry is None:
            if s.launch != self.n:
                raise RuntimeError(f"slot {self.slot_id} committed at launch {s.launch} of {self.n}")
            s.carry = self.rings["io_state"][s.launch & 1].cpu().numpy()[:, s.kept - 1 : s.kept].copy()

    # --- launches
    def _plan(self, n: int, hold: frozenset) -> _Launch:
        """The rows of launch n: the committed state of every slot, advanced through the unread launch, if there is one."""
        unread = self.in_flight[-1] if self.in_flight else None
        shape = (SLOTS, ROWS)
        ids = np.full(shape, float(PAD_TOKEN), np.float32)
        draft_index, token_index = np.full(shape, -1, np.int32), np.full(shape, -1, np.int32)
        tails, live = np.zeros((SLOTS, 3), np.int32), np.zeros(shape, np.float32)
        keys, inverse, sign = np.zeros(shape, np.int32), np.ones(shape, np.float32), np.zeros(shape, np.float32)
        runs, carry, carry_row = {}, np.zeros((3, 1, 1024), np.float32), -1
        for i, s in enumerate(self.slots):
            tails[i] = s.tail
            if not s.active:
                continue
            before = unread.slots.get(i) if unread else None
            if before is not None and (before.generation != self.generation[i] or before.held):
                before = None
            now = s
            if before is not None:
                tail = (s.tail + [int(x) for x in s.rows()[0][: before.kept]])[-3:]
                now = dataclasses.replace(s, pos=s.pos + before.kept, tail=tail,
                                          prompt=s.prompt[before.kept :] if before.prompt else [])
            tails[i] = now.tail
            if before is not None and not now.prompt:  # the unread launch's new token and its drafts
                rows = LIVE_ROWS
                token_index[i, 0] = ROWS * i + before.token_row
                draft_index[i, 1:] = np.minimum(np.arange(ROWS - 1), DRAFTS - 1)
            else:
                ids[i], rows = now.rows()
            live[i, :rows] = 1.0
            run = runs[i] = _SlotRun(self.generation[i], now.pos, rows, bool(now.prompt), i in hold)
            if run.prompt:
                run.accept, run.kept, run.token_row = 0, rows, rows - 1
            elif self.depth > 1:
                run.accept = synthetic_accept(self.synthetic_length, n, i) if rows > 1 else 0
                run.kept, run.token_row = run.accept + 1, run.accept
            if not s.sampling.greedy and not s.filtered:
                keys[i] = smp.row_keys(s.noise_seed, now.pos + np.arange(ROWS))
                inverse[i], sign[i] = np.float32(1.0) / np.float32(s.sampling.temperature), -1.0
            if i == self.slot_id:
                if before is not None:
                    carry_row = before.kept - 1
                elif s.carry is not None:
                    carry = s.carry
                elif s.launch == n - 1:
                    carry_row = s.kept - 1
                else:
                    raise RuntimeError(f"slot {i} committed at launch {s.launch}, its state is gone at launch {n}")
        own = runs.get(self.slot_id)
        inputs = host.slot_step(own.pos if own else IDLE_POSITION)
        if own is None:
            for name in ("win_slot", "comp_slot_r2", "comp_slot_r1"):
                inputs[name] = np.full_like(inputs[name], OOB)
        inputs.update(carry_r2=carry, carry_idx=np.array([[carry_row]], np.int32), row_tails=tails)
        for name, a in dict(row_host_ids=ids, row_didx=draft_index, row_tidx=token_index, moe_live=live, smp_keys=keys,
                            smp_inv=inverse, smp_neg=sign).items():
            inputs[name] = a.reshape(-1, 1)
        return _Launch(n, runs, inputs, int(live.sum()))

    def _launch_target(self, hold: frozenset) -> _Launch:
        launch = self._plan(self.n + 1, hold)
        self.n = launch.n
        side, r = launch.n & 1, self.resident
        written = {name: self.rings[name][side] for name in ("io_tokens", "io_state")}
        if self.in_flight:
            previous = self.in_flight[-1]
            previous = [previous.outs[0], previous.outs[1], previous.drafts]
        else:
            previous = [self.rings[name][side ^ 1] for name in ("io_tokens", "io_state", "io_drafts")]
        step = self.target_input.put(launch.n, launch.inputs)
        launch.outs = self._target(launch.live)(step, *(written.get(x, r[x]) for x in self.target_args), *previous)
        self.target_input.used()
        launch.event = compat.record_event()
        return launch

    def _launch_drafter(self, launch: _Launch) -> None:
        r, written = self.resident, self.rings["io_drafts"][launch.n & 1]
        step = self.drafter_input.put(launch.n, self._drafter_inputs(launch))
        args = [written if x == "io_drafts" else r[self._tensor_name(dsv41_dspark_kernel, x)] for x in self.drafter_args]
        launch.drafts = self.drafter(step, launch.outs[2], launch.outs[0], *args)[0]
        self.drafter_input.used()
        launch.event = compat.record_event()

    def _drafter_inputs(self, launch: _Launch) -> dict:
        """The drafter's window is a ring of 128 positions, slots 128 .. 132 hold the draft block."""
        ids = np.zeros((SLOTS, ROWS), np.float32)
        ids[:, 1:DRAFTS] = NOISE_TOKEN
        index = np.full((SLOTS, ROWS), -1, np.int32)
        first = [0, 5, 6, 7]  # the block's first token, also in the padding rows
        for i, run in launch.slots.items():
            s = self.slots[i]
            if self.depth == 1:  # committed
                ids[i, first] = s.last
            elif run.held:
                ids[i, first] = launch.inputs["row_host_ids"][ROWS * i]
            else:
                done = run.pos + run.rows - s.pos if run.prompt else 0
                if run.prompt and len(s.prompt) > done:  # the prompt goes on
                    ids[i, first] = s.prompt[done]
                else:
                    index[i, first] = ROWS * i + run.token_row
        own = launch.slots.get(self.slot_id)
        if own is None or own.held:
            kept, newest = 0, own.pos - 1 if own else -1
            rows = newest + np.arange(ROWS)
        else:
            kept, newest = own.kept, own.pos + own.kept - 1
            rows = own.pos + np.arange(ROWS)
        ring = newest - (newest - np.arange(WINDOW)) % WINDOW  # the position in each ring slot
        visible = np.concatenate([ring >= 0, np.arange(ROWS) < DRAFTS])
        out = {
            "dwin_slot": np.where(np.arange(ROWS) < kept, rows % WINDOW, OOB).astype(np.int32).reshape(ROWS, 1),
            "bwin_slot": _block_slots(),
            "bwin_mask": np.tile(np.where(visible, 0.0, -1e30).astype(np.float32), (ROWS, 1)),
            "row_host_ids": ids.reshape(-1, 1),
            "row_tidx": index.reshape(-1, 1),
        }
        out["cos_m"], out["sin_m"] = host.rope_rows(rows, False)
        out["cos_b"], out["sin_b"] = host.rope_rows(newest + 1 + np.arange(ROWS), False)
        return out

    # --- readback
    def _read_tokens(self, launch: _Launch) -> np.ndarray:
        """[slots, rows] tokens of the target."""
        tokens, bad = compat.readback_many([launch.outs[0], launch.outs[9]], launch.event)
        if bad := int(bad.sum()):
            self.bad_positions += bad
            logger.warning("rank %d: %d corrupted key positions in launch %d (%d so far)", self.rank, bad, launch.n,
                           self.bad_positions)
        tokens = tokens.view(SLOTS, ROWS).to(torch.int64).numpy()
        filtered = [i for i in launch.slots if self.slots[i].filtered]
        if filtered and self.depth == 1:
            tokens = self._sample_on_host(launch, tokens.copy(), filtered)
        return self._checked(self.shared_tokens.share(launch.n, tokens, filtered), "tokens", launch)

    def _read_drafts(self, launch: _Launch) -> np.ndarray:
        (drafts,) = compat.readback_many([launch.drafts], launch.event)
        drafts = drafts.numpy().astype(np.int64)
        return self._checked(self.shared_drafts.share(launch.n, drafts), "drafts", launch)

    def _checked(self, tokens: np.ndarray, what: str, launch: _Launch) -> np.ndarray:
        if tokens.min() < 0 or tokens.max() >= VOCAB:  # a NaN row's arg-max
            slots = sorted(set(np.argwhere((tokens < 0) | (tokens >= VOCAB))[:, 0].tolist()))
            raise RuntimeError(f"{what} outside the vocabulary in slots {slots} of launch {launch.n}: "
                               f"{[(launch.slots.get(i), tokens[i].tolist()) for i in slots]}")
        return tokens

    def _sample_on_host(self, launch: _Launch, tokens: np.ndarray, slots: list) -> np.ndarray:
        """Rank 0 samples the rows of these slots from their logits, gathered from all ranks."""
        dist = torch.distributed
        rows = torch.tensor([ROWS * i + j for i in slots for j in range(ROWS)])
        part = launch.outs[8].cpu()[rows].contiguous()
        parts = [torch.empty_like(part) for _ in range(RANKS)] if self.rank == 0 else None
        dist.gather(part, parts, dst=0, group=self.group)
        if self.rank == 0:
            logits = torch.cat(parts, 1)[:, :VOCAB].view(len(slots), ROWS, VOCAB)
            for i, x in zip(slots, logits):
                position = launch.slots[i].pos
                tokens[i] = [smp.draw(row, self.slots[i].sampling, position + j) for j, row in enumerate(x)]
        return tokens

    def _commit(self, launch: _Launch, tokens: np.ndarray, committed: dict) -> set:
        """Advance the slots that the launch ran and that still hold the same request; returns them."""
        served = set()
        for i, run in launch.slots.items():
            s = self.slots[i]
            if run.generation != self.generation[i]:
                continue
            served.add(i)
            if run.held:
                continue
            if s.pos != run.pos:
                raise RuntimeError(f"slot {i} ran at position {run.pos} and is at {s.pos}")
            rows, count = s.rows()
            if run.prompt:
                s.prompt = s.prompt[count:]
                new = [] if s.prompt else [int(tokens[i, run.token_row])]
                s.last = s.prompt[0] if s.prompt else new[0]
            else:
                if run.accept is None:
                    run.accept = next((j for j in range(count - 1) if rows[1 + j] != tokens[i, j]), count - 1)
                    run.kept, run.token_row = run.accept + 1, run.accept
                new = [int(x) for x in rows[1 : 1 + run.accept]] + [int(tokens[i, run.token_row])]
                s.last = new[-1]
            if new:
                committed.setdefault(i, []).extend(new)
            s.tail = (s.tail + [int(x) for x in rows[: run.kept]])[-3:]
            s.pos += run.kept
            s.launch, s.kept, s.carry, s.drafts = launch.n, run.kept, None, []
        return served

    def _take_drafts(self, launch: _Launch, drafts: np.ndarray) -> None:
        for i, run in launch.slots.items():
            s = self.slots[i]
            if run.generation == self.generation[i] and not run.held and not s.prompt:
                s.drafts = drafts[i].tolist()

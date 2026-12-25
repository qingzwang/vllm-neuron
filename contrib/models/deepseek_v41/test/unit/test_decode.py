# SPDX-License-Identifier: Apache-2.0
"""The decoder's bookkeeping, with a model on the CPU whose next token depends on the last one only."""

import inspect

import numpy as np
import pytest
import torch

pytest.importorskip("nkilib")

from deepseek_v41_neuron import compat  # noqa: E402
from deepseek_v41_neuron.gk import decode  # noqa: E402
from deepseek_v41_neuron.gk.dspark import dsv41_dspark_kernel  # noqa: E402
from deepseek_v41_neuron.gk.dsv41_gk import dsv41_decode_giga_kernel_trn2  # noqa: E402
from deepseek_v41_neuron.gk.sampling import Sampling  # noqa: E402

SLOTS, ROWS = decode.SLOTS, decode.ROWS


def following(token):
    return (np.asarray(token).astype(np.int64) * 7 + 3) % 1000 + 5


def chain(token, n):
    out = []
    for _ in range(n):
        token = int(following(token))
        out.append(token)
    return out


class Upload:
    def __init__(self, shape, dtype, device):
        self.buffers, self.n = [torch.zeros(shape, dtype=dtype) for _ in range(2)], 0

    def put(self, host):
        self.n += 1
        return self.buffers[self.n % 2].copy_(host)

    def used(self):
        pass


class Core(decode.DecodeCore):
    """Rank 0, slot 0. ``right(token)``: how many of the 5 drafts after a token are right."""

    def __init__(self, right=lambda token: 5, **kwargs):
        super().__init__(0, 1 << 20, **kwargs)
        self.right, self.expert_slots = right, []
        self.resident = {
            "io_tokens": torch.zeros(128, 1, dtype=torch.int64),
            "io_state": torch.zeros(3, 8, 1024),
            "io_drafts": torch.zeros(16, 5),
            "io_main_hidden": torch.zeros(1),
        }
        self.rings = {n: (self.resident[n], self.resident[n].clone()) for n in ("io_tokens", "io_state", "io_drafts")}
        self.shared_tokens = self.shared_drafts = self
        idle = self._plan(0, frozenset())
        self.target_input = decode._PackedInput("target", idle.inputs, None)
        self.drafter_input = decode._PackedInput("drafter", self._drafter_inputs(idle), None)
        self.target_args = self._resident_args(dsv41_decode_giga_kernel_trn2)
        self.drafter_args = self._resident_args(dsv41_dspark_kernel)
        self.drafter = self.draft

    @staticmethod
    def share(n, own, replaced=()):
        return own

    @staticmethod
    def unpack(ring, buffer):
        return {n: buffer.numpy()[o : o + s].view(t).reshape(shape) for n, o, s, shape, t in ring.layout}

    def _target(self, live):
        return self.verify

    def verify(self, step, *args):
        *resident, tokens, state, drafts = args
        x, args = self.unpack(self.target_input, step), dict(zip(self.target_args, resident))
        ids = x["row_host_ids"].reshape(SLOTS, ROWS).astype(np.int64)
        index = x["row_didx"].reshape(SLOTS, ROWS)
        ids = np.where(index >= 0, np.take_along_axis(drafts.numpy(), index.clip(0), 1), ids).astype(np.int64)
        index = x["row_tidx"].reshape(-1)
        ids = np.where(index >= 0, tokens.numpy()[index.clip(0), 0], ids.reshape(-1)).reshape(SLOTS, ROWS)
        for i, s in enumerate(self.slots):
            if s.active and x["moe_live"].reshape(SLOTS, ROWS)[i, 0]:
                before = x["row_tails"][i, 2]
                assert before == decode.PAD_TOKEN or ids[i, 0] == following(before)
        if self.slots[0].active and x["row_tails"][0, 2] != decode.PAD_TOKEN:  # the carry: the state of the row before
            row = int(x["carry_idx"][0, 0])
            carry = state[0, row, 0] if row >= 0 else x["carry_r2"][0, 0, 0]
            assert int(carry) == x["row_tails"][0, 2]
        args["io_tokens"].copy_(torch.from_numpy(following(ids)).view(128, 1))
        args["io_state"][:] = torch.from_numpy(ids[0].astype(np.float32))[None, :, None]
        return args["io_tokens"], args["io_state"], None, None, None, None, None, None, None, torch.zeros(1)

    def draft(self, step, hidden, tokens, *args):
        x, out = self.unpack(self.drafter_input, step), dict(zip(self.drafter_args, args))["io_drafts"]
        index = x["row_tidx"].reshape(-1)
        ids = np.where(index >= 0, tokens.numpy()[index.clip(0), 0], x["row_host_ids"].reshape(-1)).reshape(SLOTS, ROWS)
        for i in range(SLOTS):
            first = int(ids[i, 0])
            drafts = chain(first, 5)
            right = self.right(first)
            out[i] = torch.tensor(drafts[:right] + [1] * (5 - right))
        return (out,)


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    class Done:
        def synchronize(self):
            pass

    monkeypatch.setattr(compat, "record_event", Done)
    monkeypatch.setattr(compat, "UploadRing", Upload)
    monkeypatch.setattr(compat, "readback_many", lambda tensors, event: [t.clone() for t in tensors])
    monkeypatch.setattr(decode.host, "rope_rows", lambda p, c: (np.zeros((len(p), 32), np.float32),) * 2)


def admit(core, slot, prompt, first=None):
    core.admit(slot, prompt, Sampling(), first, np.full((3, 1, 1024), prompt[-1], np.float32))


def run(core, steps, out, hold=()):
    for _ in range(steps):
        for slot, tokens in core.step(hold).items():
            out.setdefault(slot, []).extend(tokens)


@pytest.mark.parametrize("length", [0.0, 1.0, 3.51, 6.0])
def test_tokens_through_admissions_holds_and_releases(length):
    core, out = Core(right=(lambda t: t % 6) if not length else (lambda t: 5), synthetic_length=length), {}
    prompts = {0: [40, *chain(40, 9)], 3: [50, *chain(50, 4)], 7: [60, *chain(60, 1)]}
    admit(core, 0, prompts[0], int(following(prompts[0][-1])))
    run(core, 3, out)
    admit(core, 3, prompts[3], int(following(prompts[3][-1])))
    run(core, 4, out)
    before = {i: len(out[i]) for i in out}
    run(core, 3, out, hold=(0,))
    # the first of the held steps may still read a launch from before
    assert len(out[0]) <= before[0] + 6 and len(out[3]) > before[3]
    admit(core, 7, prompts[7])  # no first token: the prompt runs through the target
    run(core, 5, out)
    core.release(3)
    finished = list(out.pop(3))
    run(core, 5, out)
    assert 3 not in out
    for slot, tokens in {**out, 3: finished}.items():
        first = prompts[slot][-1] if slot == 7 else int(following(prompts[slot][-1]))
        assert tokens == chain(first, len(tokens))
    assert core.slots[0].pos == len(prompts[0]) + len(out[0])
    admit(core, 3, prompts[0], int(following(prompts[0][-1])))
    again = {}
    run(core, 4, again)
    assert again[3] == chain(following(prompts[0][-1]), len(again[3]))


def test_accepted_drafts_equal_the_right_ones():
    core = Core(right=lambda t: 2)
    admit(core, 0, [40], int(following(40)))
    core.step()
    for _ in range(5):
        assert len(core.step()[0]) == 3


def test_synthetic_acceptance_length():
    drawn = [decode.synthetic_accept(3.51, n, s) + 1 for n in range(2000) for s in range(4)]
    assert set(drawn) == {3, 4} and abs(np.mean(drawn) - 3.51) < 0.02
    assert decode.synthetic_accept(9.0, 0, 0) == 5 and decode.synthetic_accept(1.0, 0, 0) == 0


def test_every_kernel_input_is_supplied():
    core = Core()
    for kernel, ring, own, extra in (
        (dsv41_decode_giga_kernel_trn2, core.target_input, core.target_args, {"prev_tokens", "prev_state", "prev_drafts"}),
        (dsv41_dspark_kernel, core.drafter_input, core.drafter_args, {"main_hidden", "target_tokens"}),
    ):
        names = {n for n, p in inspect.signature(kernel).parameters.items() if p.annotation is inspect.Parameter.empty}
        assert {x[0] for x in ring.layout} | extra <= names

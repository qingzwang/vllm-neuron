# SPDX-License-Identifier: Apache-2.0
"""Compiles and runs the prefill's programs by name."""

from __future__ import annotations

import time
import traceback

import torch

from deepseek_v41_neuron import compat

TP = 4


def _named(fn, name: str):
    """``fn`` behind a code object of its own. Graphs are cached by code object and only tensors are guarded, so two
    programs made from one function would take each other's graphs."""

    def program(*args):
        return fn(*args)

    program.__code__ = program.__code__.replace(co_name="pf_" + name)
    return program


class Programs:
    def __init__(self, dist, log):
        self.dist, self.log = dist, log
        self.compiled = {}

    def run(self, name: str, fn, *args):
        """``fn(*args)`` as the program ``name``. The arguments are tensors, or lists and dicts of them; everything else
        that ``fn`` uses must be the same in every call of that name."""
        if name in self.compiled:
            with self.dist.scope():  # a changed shape compiles again, with the same options
                return self.compiled[name](*args)
        t0 = time.time()
        program = self.compiled[name] = self._compile(name, _named(fn, name), args)
        with self.dist.scope():
            out = program(*args)
        compat.synchronize()
        compat.barrier()
        self.log("program %s ready in %.0f s", name, time.time() - t0)
        return out

    def _compile(self, name: str, fn, args):
        """The programs of the ranks of a chip differ, those of the chips do not: the first chip fills the cache."""
        failed = torch.zeros(1)
        if self.dist.rank < TP:
            try:
                with compat.compile_only(), self.dist.scope():
                    self._wrap(fn)(*args)
            except Exception:  # reported on every rank below
                traceback.print_exc()
                failed += 1
        torch.distributed.all_reduce(failed)
        if failed.item():
            raise RuntimeError(f"program {name} failed to compile")
        return self._wrap(fn)

    @staticmethod
    def _wrap(fn):
        return compat.compile_program(fn, guard_filter_fn=torch.compiler.keep_tensor_guards_unsafe)

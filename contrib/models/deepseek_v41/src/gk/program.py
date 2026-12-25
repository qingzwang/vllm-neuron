# SPDX-License-Identifier: Apache-2.0
"""Compiled programs of the decode kernels."""

from __future__ import annotations

import nki
import nki.language as nl
from nki.collectives import ReplicaGroup

from .. import compat

RANKS = 64
GROUPS = {
    "chip_group": [list(range(c, c + 4)) for c in range(0, RANKS, 4)],
    **{name: [list(range(RANKS))] for name in ("ep_group", "tp_group", "vocab_group")},
}


def program(kernel, names: list, constants: dict, packed=None, groups: bool = True):
    """``kernel`` as a device program whose positional tensors are ``names``. ``packed`` (``decode._PackedInput``): the
    input ``packed.name`` is one uint8 buffer and the kernel gets typed views of it."""
    bound = dict(constants)
    cells = GROUPS if groups else {}
    views = packed.layout if packed else []

    def call(*tensors):
        args = dict(zip(names, tensors, strict=True))
        if packed:
            buffer = args.pop(packed.name)
            for name, offset, size, shape, dtype in views:
                args[name] = buffer[offset : offset + size].view(getattr(nl, dtype)).reshape(shape)
        return kernel(**args, **{n: ReplicaGroup([list(c) for c in cell]) for n, cell in cells.items()}, **bound)

    # NKI takes a kernel's inputs from its signature
    scope = {"call": call}
    exec(f"def {kernel.__name__}({', '.join(names)}):\n    return call({', '.join(names)})\n", scope)
    fn = scope[kernel.__name__]
    fn.__module__ = kernel.__module__
    fn._dsv41_bound = repr((kernel.__module__, kernel.__name__, names, sorted(bound.items()), sorted(cells), views))
    wrapped = compat.wrap_nki(nki.jit(fn))

    def run(*tensors):
        return wrapped(*tensors)

    # Compiled graphs are kept by code object, of which every program needs its own
    run.__code__ = run.__code__.replace(co_name=f"{kernel.__name__}_{fn._dsv41_key}")
    return compat.compile_program(run)

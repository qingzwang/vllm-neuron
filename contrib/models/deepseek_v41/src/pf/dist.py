# SPDX-License-Identifier: Apache-2.0
"""A rank's place in the prefill: 64 ranks, 16 chips of 4. Rank 4c + t is tensor-parallel rank t of chip c."""

from __future__ import annotations

import torch

from deepseek_v41_neuron import compat
from deepseek_v41_neuron.cp import layout as L

_COMPILER_ARGS = [
    "--model-type=generic",
    "--auto-cast=none",
    "-O1",
    # One module for the whole graph: split around its big operations it ran about 10 times slower, and a module that is
    # shared between two places runs its collectives twice an execution, which can stall
    "--internal-hlo2tensorizer-options=--experimental-unsafe-fp8e4m3fn-as-fp8e4m3 "
    "--modular-flow-mac-threshold=1000000 --hierarchy-splitter=false",
    "--internal-backend-options=--enable-verifier=false",
    "--hbm-scratchpad-page-size=3584",
    "--layer-unroll-factor=0",
]


class Dist:
    """Rank, device and process groups. Every rank creates one, at the same point."""

    def __init__(self, device):
        self.rank, self.dev = torch.distributed.get_rank(), device
        if torch.distributed.get_world_size() != L.WORLD:
            raise ValueError(f"the prefill runs on {L.WORLD} ranks")
        self.world_pg = compat.Group([list(range(L.WORLD))], self.rank).device_group
        self.tp_pg = compat.Group([list(g) for g in L.tp_groups()], self.rank).device_group
        # not used by torch code, but its registration covers the kernels' gathers over the chips
        self.cp_pg = compat.Group([list(g) for g in L.cp_groups()], self.rank).device_group
        torch._dynamo.config.cache_size_limit = 1 << 20
        torch._dynamo.config.accumulated_cache_size_limit = 1 << 20

    @staticmethod
    def scope():
        return compat.compile_scope(_COMPILER_ARGS)

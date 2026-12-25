# SPDX-License-Identifier: Apache-2.0
"""All-gather over the chips and then over a chip's ranks, inside one kernel.

The groups are arguments that list every group of the partition, so the program is the same on every rank. Both programs of a
rank must issue the collective. The inputs come from another program, whose other half may still be writing: they are synced
first, and the output is synced before it is read. Shared buffers have fixed names, as the two programs are traced
separately."""

import nki
import nki.collectives as ncc
import nki.language as nl




def _rg(cells):
    return ncc.ReplicaGroup([list(c) for c in cells])


# ---- plain collectives ---------------------------------------------------------------------------------------------


@nki.jit
def cp_tp_gather_kernel(x, cp_cells, tp_cells):
    """World gather of KV-like rows as two group gathers: x [r, W] on rank (c, t) -> [TP, CP, r, W] as
    [TP CP r, W], block (t', c') = the rows of the rank at position c' of the CP group of this chip's TP rank t'.
    The CP all-gather goes into a kernel-internal buffer and the TP all-gather of that buffer writes the output, so
    the result needs no concatenation copy (the caller reorders the blocks to rank-major by a view).

    Unlike the kernels above this one takes its input as produced and leaves the output without an exit barrier,
    and its two HBM buffers are unnamed (allocation order names them, the same in both programs): it is the exact
    device program of the gather the release was validated with, kept as it was."""
    r, W = x.shape
    cp, tp = len(cp_cells[0]), len(tp_cells[0])
    out = nl.ndarray((tp * cp * r, W), dtype=x.dtype, buffer=nl.shared_hbm)
    mid = nl.ndarray((cp * r, W), dtype=x.dtype, buffer=nl.shared_hbm)
    ncc.all_gather(srcs=[x[0:r, 0:W]], dsts=[mid], replica_group=_rg(cp_cells), collective_dim=0)
    ncc.all_gather(srcs=[mid], dsts=[out[0:tp * cp * r, 0:W]], replica_group=_rg(tp_cells), collective_dim=0)
    return out


# ---- fused forms ---------------------------------------------------------------------------------------------------


_P = 128

# SPDX-License-Identifier: Apache-2.0
"""LNC2 entry sync of kernel inputs.

On LNC2 the compiler splits an XLA op across the two physical cores, and each core then runs the next custom call
(an NKI kernel) as soon as its own half is done. Without a sync, a kernel's program can read an input tensor before
the other core has finished writing its half of it. For ordinary data that is silent numeric noise. For a tensor
that sets a loop trip count (the MoE kernel's `conditions`, the indexer's positions / bounds) the two programs can
run different numbers of iterations. Every iteration with a core_barrier then leaves the barrier semaphores of the
two cores off by one for good, and a later barrier (in any program) deadlocks: the device hangs with no exec timeout
in a different program each time.

sync_inputs(*ts): one core_barrier per input tensor (both programs reach the kernel; the barrier on `data` orders
it after the other core's writes to it) before any of them is read.
"""

import nki.isa as nisa


def sync_inputs(*ts):
    for t in ts:
        if t is not None:
            nisa.core_barrier(t, (0, 1))

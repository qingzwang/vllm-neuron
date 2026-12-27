# SPDX-License-Identifier: Apache-2.0
"""Rows of a store by index (NKI, LNC2: a program reads half of them)."""

import nki
import nki.isa as nisa
import nki.language as nl

from deepseek_v41_neuron.pf.kernels.lnc import sync_inputs

_P = 128


@nki.jit
def take_rows_kernel(store, rows):
    """store [N, W] bf16, rows int32 [R, 1] -> [R, W]: row rows[i] of the store, zeros for -1."""
    R, W = rows.shape[0], store.shape[1]
    begin, end = ((0, (R + 1) // 2), ((R + 1) // 2, R))[nl.program_id(0)]
    out = nl.ndarray((R, W), dtype=store.dtype, buffer=nl.shared_hbm, name="take_out")
    sync_inputs(store, rows, out)
    for at in range(begin, end, _P):
        n = min(_P, end - at)
        index, tile = nl.ndarray((n, 1), dtype=nl.int32, buffer=nl.sbuf), nl.ndarray((n, W), dtype=store.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=index, src=rows[at : at + n, 0:1])
        nisa.memset(dst=tile, value=0.0)
        nisa.dma_copy(dst=tile, src=store.ap(pattern=[[W, n], [1, W]], offset=0, vector_offset=index, indirect_dim=0),
                      oob_mode=nisa.oob_mode.skip)
        nisa.dma_copy(dst=out[at : at + n, 0:W], src=tile)
    nisa.core_barrier(out, (0, 1))
    return out

# SPDX-License-Identifier: Apache-2.0
"""Gathers of the context for the decoder tail.

tail_ctx_gather_kernel: a rank's rows [L, D] -> [pieces, TP, CP, L / pieces, D] as [TP CP L, D], over the chips and then over a
chip's ranks, piece by piece. layout.context_row gives the row of a position.

Only the live pieces run: the first, then doubling groups in a loop whose count is an input. The rows of skipped pieces are
stale, and nothing reads positions past the live context. Skipping collectives needs
NEURON_RT_EXPERIMENTAL_CC_CONTROL_FLOW_ENABLE=1."""

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl


def _group(cells):
    return ncc.ReplicaGroup([list(c) for c in cells])


def live_chunks(pieces: int) -> list:
    """[(first piece, count)]: [0, 1), then doubling [1, 2), [2, 4), ..."""
    out, start = [(0, 1)], 1
    while start < pieces:
        out.append((start, min(start, pieces - start)))
        start *= 2
    return out


def _live_loop(live_pieces, pieces, chunk, tag):
    live_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_live")
    nisa.dma_copy(dst=live_sb, src=live_pieces.reshape((1, 1)), name=f"{tag}_live_ld")
    chunks = live_chunks(pieces)
    flags = [nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_flag{i}") for i in range(len(chunks))]
    chunk(*chunks[0])
    for i, (start, count) in enumerate(chunks[1:], start=1):
        nisa.tensor_scalar(dst=flags[i], data=live_sb, op0=nl.greater, operand0=start)
        reg = nisa.register_alloc()
        nisa.register_load(reg, flags[i])
        nl.fori_loop(0, reg, lambda _, s=start, n=count: chunk(s, n))


@nki.jit
def tail_ctx_gather_kernel(local, live_pieces, pieces, cp_cells, tp_cells, tag):
    rows, width = local.shape
    cp, tp = len(cp_cells[0]), len(tp_cells[0])
    piece_rows = rows // pieces
    block_rows = tp * cp * piece_rows
    cpg, tpg = _group(cp_cells), _group(tp_cells)
    out = nl.ndarray((tp * cp * rows, width), dtype=local.dtype, buffer=nl.shared_hbm, name=f"{tag}_out")
    mids = [nl.ndarray((cp * piece_rows, width), dtype=local.dtype, buffer=nl.shared_hbm, name=f"{tag}_mid{p}")
            for p in range(pieces)]

    def chunk(start, count):
        for p in range(start, start + count):
            ncc.all_gather(srcs=[local[p * piece_rows:(p + 1) * piece_rows, 0:width]], dsts=[mids[p]],
                           replica_group=cpg, collective_dim=0)
            ncc.all_gather(srcs=[mids[p]], dsts=[out[p * block_rows:(p + 1) * block_rows, 0:width]],
                           replica_group=tpg, collective_dim=0)

    _live_loop(live_pieces, pieces, chunk, tag)
    return out



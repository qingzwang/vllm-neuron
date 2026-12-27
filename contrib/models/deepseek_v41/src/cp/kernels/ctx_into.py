# SPDX-License-Identifier: Apache-2.0
"""Gathers of a prompt's context into buffers that live as long as the engine: one copy in HBM for programs of every size,
at fixed addresses. Pieces past the live context are skipped (tail_gather.py)."""

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from deepseek_v41_neuron.cp.kernels.tail_gather import _group, _live_loop


@nki.jit
def ctx_gather_into_kernel(local, live_pieces, out, pieces, cp_cells, tp_cells, tag):
    """local [L, D] -> out [TP CP L, D] (in place; layout [pieces, TP, CP, L / pieces, D]).

    The gathers write to buffers of a piece, whose rows are then copied. A gather straight into ``out`` makes the compiler
    copy all of ``out`` at the end, live or not: 604 MB, 3.7 ms for a context of 1M positions."""
    rows, width = local.shape
    cp, tp, me = len(cp_cells[0]), len(tp_cells[0]), nl.program_id(0)
    piece_rows = rows // pieces
    block_rows = tp * cp * piece_rows
    half = block_rows // 2
    cpg, tpg = _group(cp_cells), _group(tp_cells)
    mids, blocks = ([nl.ndarray((n, width), dtype=local.dtype, buffer=nl.shared_hbm, name=f"{tag}_{name}{i}")
                     for i in range(2)] for name, n in (("mid", cp * piece_rows), ("block", block_rows)))

    def chunk(start, count):
        for p in range(start, start + count):
            mid, block = mids[p % 2], blocks[p % 2]
            ncc.all_gather(srcs=[local[p * piece_rows:(p + 1) * piece_rows, 0:width]], dsts=[mid],
                           replica_group=cpg, collective_dim=0)
            ncc.all_gather(srcs=[mid], dsts=[block], replica_group=tpg, collective_dim=0)
            nisa.core_barrier(block, (0, 1))
            nisa.dma_copy(dst=out[p * block_rows + me * half:p * block_rows + (me + 1) * half, 0:width],
                          src=block[me * half:(me + 1) * half, 0:width], name=f"{tag}_put{p}")
            nisa.core_barrier(out, (0, 1))

    _live_loop(live_pieces, pieces, chunk, tag)
    nisa.core_barrier(out, (0, 1))
    return out


@nki.jit
def key_gather_into_kernel(local, live_pieces, out, pieces, block, cp_cells, tag):
    """local [L, D] (block rows a page) -> out [CP L, D] in logical order (in place)."""
    rows, width = local.shape
    cp = len(cp_cells[0])
    piece_rows = rows // pieces
    piece_blocks = piece_rows // block
    bw = block * width
    cpg = _group(cp_cells)
    rank_major = [nl.ndarray((cp * piece_rows, width), dtype=local.dtype, buffer=nl.shared_hbm,
                             name=f"{tag}_rm{p}") for p in range(pieces)]
    out_blocks = out.reshape((pieces, piece_blocks, cp, bw))

    def chunk(start, count):
        for p in range(start, start + count):
            ncc.all_gather(srcs=[local[p * piece_rows:(p + 1) * piece_rows, 0:width]], dsts=[rank_major[p]],
                           replica_group=cpg, collective_dim=0)
            nisa.dma_copy(dst=out_blocks[p],
                          src=rank_major[p].ap(pattern=[[bw, piece_blocks], [piece_blocks * bw, cp], [1, bw]], offset=0),
                          name=f"{tag}_order{p}")

    _live_loop(live_pieces, pieces, chunk, tag)
    return out



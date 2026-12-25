# SPDX-License-Identifier: Apache-2.0
"""Where the rows of a prefill step and of the KV stores are.

Ranks. ``rank = c * TP + t``: a TP group is the 4 ranks of a chip, a CP group the 16 ranks with the same ``t``.

Rows. A step has n consecutive positions, a multiple of 512. Their blocks of 32 are dealt round-robin over the CP
indices: block s (counted from position 0) is on CP index s % 16. The n / 16 rows of a CP index, in position order, are
its "CP rows"; rank t of its TP group holds the t-th quarter of them, the "residual rows". A TP all-gather of residual
rows gives the CP rows. A world all-gather gives the rows of all ranks in rank order, the "world order".

Stores. The KV of a prompt is kept in pages of 512 positions, one block a CP index, at the same page number everywhere:
  win{L}     window KV of encoder layer L, bf16 [512]: rank t keeps rows [8t, 8t + 8) of a block
  cmp1       compressed KV of layer 20, one row a position: as win
  cmp2_{g}   compressed KV of layers 2, 8 and 14, one row two positions (a "group"): 16 a block, 4 a rank
  idx1, idx2_{g}  their index keys: every rank keeps all of its CP index's block
Compressed rows are records of 288 16-bit words: 512 FP8 codes and 32 bf16 scales. The index keys of a block are one tile
[128, keys] of FP8 codes and an fp32 scale a key."""

from __future__ import annotations

import torch

TP, CP = 4, 16
WORLD = TP * CP
BLOCK = 32
GRANULE = CP * BLOCK  # positions of a page
WIN = 128  # the attention window
GROUPS = BLOCK // 2
WIN_SUB, CMP2_SUB = BLOCK // TP, GROUPS // TP  # rows a page a rank
KV_W, IDX_W = 512, 128
RECORD_W = (KV_W + 2 * KV_W // 16) // 2  # 16-bit words of a compressed row
KEY_W = (IDX_W + 4) // 2  # 16-bit words of an index key


def rank_of(c: int, t: int) -> int:
    return c * TP + t


def coords(rank: int) -> tuple:
    """(CP index, TP rank)."""
    return divmod(rank, TP)


def tp_groups() -> tuple:
    return tuple(tuple(rank_of(c, t) for t in range(TP)) for c in range(CP))


def cp_groups() -> tuple:
    return tuple(tuple(rank_of(c, t) for c in range(CP)) for t in range(TP))


class StepLayout:
    """The rows of a step of n positions that starts at ``first``, a multiple of 32, as offsets from ``first``."""

    def __init__(self, n: int, first: int = 0):
        if n % GRANULE or first % BLOCK:
            raise ValueError(f"a step of {n} positions at {first}")
        self.Q, self.R = n // CP, n // WORLD
        row = torch.arange(self.Q)
        block, inside = row // BLOCK, row % BLOCK
        turn = first // BLOCK
        self.cp_rows = torch.stack([(block * CP + (c - turn) % CP) * BLOCK + inside for c in range(CP)])  # [CP, Q]
        self.residual = self.cp_rows.reshape(WORLD, self.R)
        self.world = self.residual.reshape(-1)
        self.row_of = torch.empty(n, dtype=torch.int64)  # offset -> row in world order
        self.row_of[self.world] = torch.arange(n)


def sub_block_rows(rows: int, block: int, t: int) -> torch.Tensor:
    """Of ``rows`` rows in blocks, those that TP rank ``t`` keeps: the t-th quarter of every block."""
    sub = block // TP
    return (torch.arange(0, rows, block)[:, None] + t * sub + torch.arange(sub)[None]).reshape(-1)


def context_row(index, pages: int, pieces: int, sub: int):
    """Row of a logical position (or group) in a gathered context [pieces, TP, CP, pages / pieces, sub], where rank t
    keeps ``sub`` rows a block. Traced code: truncating divisions, no sign handling."""

    def split(x, n):
        q = torch.div(x, n, rounding_mode="trunc")
        return q, x - q * n

    block, inside = split(index.to(torch.int64), sub * TP)
    t, row = split(inside, sub)
    page, c = split(block, CP)
    piece, page = split(page, pages // pieces)
    return (((piece * TP + t) * CP + c) * (pages // pieces) + page) * sub + row


def selected_rows(selected, pages: int, pieces: int, sub: int):
    """Selected positions or groups (-1: none) as rows of the gathered context."""
    rows = context_row(selected.clamp(min=0), pages, pieces, sub).to(selected.dtype)
    return torch.where(selected >= 0, rows, torch.full_like(selected, -1))


def store_shapes(pages: int) -> dict:
    """{store: (rows, 16-bit words a row)} of a rank."""
    out = {f"win{layer}": (pages * WIN_SUB, KV_W) for layer in range(20)}
    out.update({f"cmp2_{g}": (pages * CMP2_SUB, RECORD_W) for g in range(3)})
    out.update({f"idx2_{g}": (pages, KEY_W * GROUPS) for g in range(3)})
    out.update({"cmp1": (pages * WIN_SUB, RECORD_W), "idx1": (pages, KEY_W * BLOCK)})
    return out

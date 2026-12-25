# SPDX-License-Identifier: Apache-2.0
"""A rank's inputs of the prefill programs, built on the host: rope rows, store rows, window and context addresses."""

from __future__ import annotations

import functools

import numpy as np
import torch

from deepseek_v41_neuron.cp import layout as L
from deepseek_v41_neuron.pf.weights import first_expert

TAIL_ROWS = 512  # rows of the decoder tail's step: one block on each CP index
WINDOW_HEAD = 136  # window rows of layers 0-19 a decode slot starts from
_HEAD_ROWS = 8  # of them on one rank, at most: consecutive positions touch at most one block of a CP index
PAD = 2  # the token id before position 0 in an Engram window
LOOK_BACK = 3  # earlier tokens of an Engram window


@functools.lru_cache(maxsize=None)
def _step_layout(rows: int) -> L.StepLayout:
    return L.StepLayout(rows)


def _rope(tables, name, positions):
    cos, sin = tables[name]
    return cos[positions].contiguous(), sin[positions].contiguous()


def _pages(table: torch.Tensor, first: int, last: int) -> torch.Tensor:
    """Pool pages [first, last) of the request; page 0, the padding page, past its table."""
    out = torch.zeros(last - first, dtype=torch.int64)
    part = table[first:last]
    out[: len(part)] = part.clamp(min=0)
    return out


def _page_rows(pages: torch.Tensor, rows: int) -> torch.Tensor:
    return (pages[:, None] * rows + torch.arange(rows)[None]).reshape(-1)


def _rotations(positions, rope) -> dict:
    out = {}
    for family in ("base", "comp"):
        out[f"cos_{family}"], out[f"sin_{family}"] = _rope(rope, family, positions)
    return out


def encoder(rank: int, ids: np.ndarray, start: int, rows: int, end: int, rope, table, *, ctx_pages: int, pieces: int,
            write_from: int) -> dict:
    """Positions [start, start + rows) of a request whose tokens end at ``end``. Rows before ``write_from`` were written
    by an earlier call or belong to a cached prefix: they are computed again, but their writes go to the padding page."""
    if start % L.GRANULE or start + rows > ctx_pages * L.GRANULE:
        raise ValueError(f"rows [{start}, +{rows}) do not fit a context of {ctx_pages} pages")
    lay = _step_layout(rows)
    c, t = L.coords(rank)
    pos, cp_pos = start + lay.residual[rank], start + lay.cp_rows[c]
    st = _rotations(pos, rope)
    st["cos_group"], st["sin_group"] = _rope(rope, "comp", pos[0::2])
    st["real"] = (pos < end).float()
    st["expert0"] = torch.tensor([first_expert(rank)])
    st["cp_row0"] = torch.tensor([c * L.TP * lay.R])
    st["tp_rows"] = torch.arange(t * lay.R, (t + 1) * lay.R)
    st["tp_heads"] = torch.arange(t * 16, (t + 1) * 16)
    st["groups_visible"] = ((pos + 1) // 2 - 1).to(torch.int32)
    st["groups_valid"] = torch.tensor([(start + rows) // 2], dtype=torch.int32)

    # window: this rank's rows of the store, the pages of [start - 128, start + rows), each query's 128 rows in them
    table = _pages(table, 0, ctx_pages)
    mine = L.sub_block_rows(lay.Q, L.BLOCK, t)
    group_pos, group_mine = cp_pos[0::2], L.sub_block_rows(lay.Q // 2, L.GROUPS, t)

    def slots(p, shift, page_rows, part=0):
        page = table[p // L.GRANULE]
        page = torch.where(p >= write_from, page, torch.zeros_like(page))
        return page * page_rows + (p % L.BLOCK >> shift) - part * page_rows

    st["window_take"], st["window_slots"] = mine, slots(cp_pos[mine], 0, L.WIN_SUB, t)
    st["groups_take"], st["groups_slots"] = group_mine, slots(group_pos[group_mine], 1, L.CMP2_SUB, t)
    st["group_tiles"] = slots(group_pos[:: L.GROUPS], 1, L.GROUPS) // L.GROUPS
    st["key_tiles"] = slots(cp_pos[:: L.BLOCK], 0, L.BLOCK) // L.BLOCK
    first = max(0, start - L.WIN) // L.GRANULE
    count = rows // L.GRANULE + 1  # the same for start == 0: one program
    st["window_read"] = _page_rows(_pages(table, first, first + count), L.WIN_SUB)
    st["one_piece"] = torch.ones(1, dtype=torch.int32)
    keys = pos[:, None] - (L.WIN - 1) + torch.arange(L.WIN)[None]
    row = L.context_row((keys - first * L.GRANULE).clamp(min=0), count, 1, L.WIN_SUB)
    st["window_rows"] = torch.where(keys >= 0, row, -1).to(torch.int32)

    # compressed context
    st["groups_read"] = _page_rows(table, L.CMP2_SUB)
    st["pages"] = table
    st["live_pieces"] = torch.tensor([-(-(start + rows) // (ctx_pages * L.GRANULE // pieces))], dtype=torch.int32)
    st.update(_tokens(lay, ids, start, rows, end))
    st.update(_last_row(rank, lay, start, rows, end))
    return st


def _tokens(lay, ids, start: int, rows: int, end: int) -> dict:
    """The token ids of [start - 3, start + rows) and, for every row in world order, its token's place among them."""
    offsets = lay.world.numpy()
    position = start - LOOK_BACK + np.arange(rows + LOOK_BACK)
    tokens = np.full(rows + LOOK_BACK, PAD, dtype=np.int32)
    inside = (position >= 0) & (position < end)
    tokens[inside] = np.asarray(ids)[position[inside]]
    tokens[position >= end] = 0
    return {
        "tokens": torch.from_numpy(tokens),
        "token_at": torch.from_numpy(LOOK_BACK + np.minimum(offsets, end - 1 - start)),
        "token_real": torch.from_numpy((start + offsets < end).astype(np.int32)),
    }


def _last_row(rank: int, lay, start: int, rows: int, end: int) -> dict:
    """Where the compressor's first half of an odd prompt's last group is: its owner rank and row there."""
    row, owner, mine = 0, 0, 0.0
    if end % 2 and start <= end - 1 < start + rows:
        owner, row = divmod(int(lay.row_of[end - 1 - start]), lay.R)
        mine = float(owner == rank)
    return {"carry_row": torch.tensor([row]), "carry_owner": torch.tensor([owner]), "carry_mine": torch.tensor([mine])}


def tail_first(end: int) -> int:
    """First position of the tail's step: its rows cover the last 128 positions before ``end``."""
    return max(0, -(-end // L.BLOCK) * L.BLOCK - TAIL_ROWS)


def tail(rank: int, end: int, rope, table, *, start: int, ctx_pages: int, pieces: int) -> dict:
    """The decoder tail of a request of ``end`` tokens, after an encoder call whose rows begin at ``start``.

    The tail computes layers 20-39 for the last 128 positions. A query there sees no window key before ``end`` - 128, so
    the result depends on ``end`` only, not on what was cached or how the prompt was cut."""
    first = tail_first(end)
    lay = L.StepLayout(TAIL_ROWS, first)
    c, t = L.coords(rank)
    pos = first + lay.residual[rank]
    st = _rotations(pos, rope)
    st["real"] = (pos < end).float()
    st["expert0"] = torch.tensor([first_expert(rank)])
    st["cp_row0"] = torch.tensor([c * L.TP * lay.R])
    keys = pos[:, None] - (L.WIN - 1) + torch.arange(L.WIN)[None]
    lowest = torch.minimum(pos, torch.full_like(pos, end - L.WIN))[:, None] if end > L.WIN else 0
    row = L.WIN + lay.row_of[(keys - first).clamp(min=0)]
    st["window_rows"] = torch.where((keys >= first) & (keys >= lowest), row, -1).to(torch.int32)
    st["keys_visible"] = pos.to(torch.int32)
    offset = pos - start  # the encoder's row of each position among its CP index's
    st["encoder_rows"] = offset // (L.CP * L.BLOCK) * L.BLOCK + offset % L.BLOCK
    pages = _pages(table, 0, ctx_pages)
    st["context_read"], st["pages"] = _page_rows(pages, L.WIN_SUB), pages
    st["context_end"] = torch.tensor([end], dtype=torch.int32)
    st["live_pieces"] = torch.tensor([-(-end // (ctx_pages * L.GRANULE // pieces))], dtype=torch.int32)
    last = torch.arange(end - L.WIN, end) if end >= L.WIN else torch.arange(L.WIN) % end
    st["last_rows"] = lay.row_of[(last - first).clamp(min=0)]
    owner, row = divmod(int(lay.row_of[end - 1 - first]), lay.R)
    st["last_owner"], st["last_row"] = torch.tensor([owner]), torch.tensor([row if owner == rank else 0])
    return st


def window_head(rank: int, end: int, table) -> dict:
    """The window rows of the last 136 positions (row j: position ``end`` - 136 + j, or j in a shorter prompt): this
    rank's store rows of them, and every row's place among all ranks'."""
    position = np.arange(end - WINDOW_HEAD, end) if end >= WINDOW_HEAD else np.arange(WINDOW_HEAD)
    read = np.zeros(_HEAD_ROWS, dtype=np.int64)
    pick = np.zeros(WINDOW_HEAD, dtype=np.int64)
    held: dict[int, int] = {}
    for j, p in enumerate(position):
        if p >= end:
            break
        t, row = divmod(int(p) % L.BLOCK, L.WIN_SUB)
        owner = L.rank_of(int(p) // L.BLOCK % L.CP, t)
        k = held.get(owner, 0)
        held[owner] = k + 1
        pick[j] = owner * _HEAD_ROWS + k
        if owner == rank:
            read[k] = max(0, int(table[p // L.GRANULE])) * L.WIN_SUB + row
    return {
        "read": torch.from_numpy(read),
        "pick": torch.from_numpy(pick),
        "mask": torch.from_numpy((position < end).astype(np.float32))[None, :, None],
    }

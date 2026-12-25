# SPDX-License-Identifier: Apache-2.0
"""``kv_stage``: the buffer between the prefill's KV and a decode slot's caches, on every rank.

A hand-off fills it with FP8 records of up to ``stage_window`` positions and kv_convert.py turns them into the slot's bf16
caches; longer hand-offs take several rounds. During a prefill the same memory holds the gathered context
(cp/engine.py)."""

COMP_ROW = 576  # bytes of a compressed row: 512 E4M3 codes, 32 bf16 scales
KB1, KB2 = 32, 16  # index keys a tile, ratio 1 and ratio 2: 128 codes and an fp32 scale a key
PIECE = 16384  # positions of a hand-off call


def _aligned(n: int) -> int:
    return -(-n // 4096) * 4096


def _pack(items) -> tuple[dict, int]:
    out, offset = {}, 0
    for name, size, count in items:
        out[name] = (offset, size, count)
        offset += _aligned(size * count)
    return out, offset


def stage_layout(positions: int) -> tuple[dict, int]:
    """{region: (byte offset, bytes of an item, items)} of the records of a window of positions, and the total size."""
    half = positions // 2
    items = [("cmp1", 8 * COMP_ROW, positions // 8)]
    items += [(f"cmp2_{g}", 4 * COMP_ROW, half // 4) for g in range(3)]
    items += [("idx1", 132 * KB1, positions // KB1)]
    items += [(f"idx2_{g}", 132 * KB2, half // KB2) for g in range(3)]
    return _pack(items)


def context_layout(positions: int) -> tuple[dict, int]:
    """The same for the prefill's gathered context: records, index tiles and the keys read from them."""
    half = positions // 2
    return _pack([("comp1", COMP_ROW, positions), ("comp2", COMP_ROW, half), ("tiles1", 132 * KB1, positions // 32),
                  ("tiles2", 132 * KB2, positions // 32), ("keys1", 128, positions), ("keys2", 128, half)])


def stage_window(context: int) -> tuple[int, int]:
    """(positions of a hand-off window, bytes of kv_stage): as many positions as fit the prefill's gathered context."""
    size = context_layout(context)[1]
    window = context
    while window > PIECE and stage_layout(window)[1] > size:
        window -= PIECE
    return window, max(size, stage_layout(window)[1])

# SPDX-License-Identifier: Apache-2.0
"""The index and mask operands of the attention kernel, against a direct definition of what every token may see."""

import pytest
import torch
from gemma4_31b_fp8_neuron.kernels.attention import (
    BLOCK, BLOCK_TOKENS, ROW, cache_operands, first_blocks, mask_operands,
)  # fmt: skip

B, NB, N = 32, 12, 600


def _step(starts, decode_positions):
    """Every row owns NB blocks, except that consecutive prefill rows of one request share theirs."""
    table = torch.randperm(N)[: (B + len(starts)) * NB].view(-1, NB).to(torch.int32)
    for r in range(1, len(starts)):
        if starts[r] == starts[r - 1] + 64:
            table[B + r] = table[B + r - 1]
    rows = [torch.arange(s, s + 64) for s in starts]
    return table, torch.cat([decode_positions, *rows]).to(torch.int32)


def _visible(table_row, blocks, mask):
    """Positions that a query sees: blocks [NB'] offsets, mask [128, NB']."""
    where = {int(b) * BLOCK: i for i, b in enumerate(table_row)}
    return sorted(where[int(o)] * BLOCK_TOKENS + t for j, o in enumerate(blocks) for t in range(128) if mask[t, j] == 0)


@pytest.mark.parametrize("window", [None, 1024])
@pytest.mark.parametrize("starts", [(0, 64, 128), (1024, 1088, 1152), (64, 320, 1216)])
def test_every_query_sees_its_past_once(window, starts):
    torch.manual_seed(0)
    decode = torch.randint(0, NB * 128 - 1, (B,))
    decode[:4] = torch.tensor([0, 127, 128, 1151])
    table, positions = _step(starts, decode)
    first = first_blocks(table, positions, B)
    masks = mask_operands(positions, first, B, NB, window)
    ops = cache_operands(table, positions, B, N)
    for q, p in enumerate(positions.tolist()):
        row = q if q < B else B + (q - B) // 64
        kind, column, r = ("d", q, q) if q < B else ("p", q - B, row - B)
        seen = _visible(table[row], ops[f"table_{kind}"][:, r], masks[f"mask_{kind}"][:, :, column])
        assert seen == list(range(0 if window is None else max(0, p - window + 1), p + 1)), (q, p)
        block, offset = int(table[row, p // 128]), p % 128
        assert int(ops[f"write_{kind}"][column]) == block * BLOCK + offset * ROW


def test_only_completed_blocks_are_transposed():
    decode = torch.arange(B) * 16 + 15  # every eighth token ends a block
    table, positions = _step((0, 64, 256), decode)
    ops = cache_operands(table, positions, B, N)
    done = ops["turn_d"].view(-1) < N * BLOCK
    assert done.tolist() == [(int(p) & 127) == 127 for p in decode]
    # The second row fills the block of the first one; the third row leaves its block half full.
    assert (ops["turn_p"].view(-1) < N * BLOCK).tolist() == [False, True, False]


def test_padding_sees_nothing_below_its_base():
    """Padding has position 0, which is negative relative to the first cached block of a row beyond the window."""
    table, positions = _step((1024,), torch.full((B,), -256))
    masks = mask_operands(positions, first_blocks(table, positions.clamp(min=0), B), B, NB, 1024)
    assert (masks["mask_d"][:, 1:] < 0).all()

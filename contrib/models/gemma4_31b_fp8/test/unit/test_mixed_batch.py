# SPDX-License-Identifier: Apache-2.0
"""Row budget and step layout of mixed batching (vllm_neuron/vllm/mixed_batch.py)."""

import numpy as np
import pytest

from vllm_neuron.vllm.mixed_batch import (
    MixedBatchConfig,
    PrefillRowBudget,
    build_mixed_layout,
    scatter_rows,
    window_blocks,
)


def test_config():
    assert MixedBatchConfig.from_neuron_config({}) is None
    config = MixedBatchConfig.from_neuron_config({"mixed_prefill_rows": [4, 1, 2]})
    assert config.prefill_rows == (0, 1, 2, 4)
    assert [config.row_bucket(n) for n in range(5)] == [0, 1, 2, 4, 4]
    with pytest.raises(RuntimeError):
        config.row_bucket(5)
    for bad in ([], [0], ["1"], 3, [True]):
        with pytest.raises(ValueError):
            MixedBatchConfig.from_neuron_config({"mixed_prefill_rows": bad})


def test_budget_cuts_chunks_to_rows():
    budget = PrefillRowBudget(4)
    assert budget.take(100, 100) == 100  # a whole prompt may end inside a row
    assert budget.rows == 2
    assert budget.take(500, 500) == 128  # a partial prompt ends on a row boundary
    assert budget.take(10, 10) == 0
    budget = PrefillRowBudget(4)
    assert budget.take(100, 300) == 64  # the token budget of the step cut the chunk to 100
    assert budget.rows == 3


def test_layout_keeps_scheduler_order():
    # requests: decode at 70, prompt chunk 128..227 (2 rows), decode at 5, whole prompt of 64 (1 row)
    layout = build_mixed_layout(
        np.array([70, 128, 5, 0]), np.array([1, 100, 1, 64]), np.array([False, True, False, True]), 32, 4
    )
    assert (layout.num_rows, layout.num_tokens) == (36, 32 + 256)
    expected = [0, *range(32, 132), 1, *range(32 + 128, 32 + 192)]
    assert layout.token_dest.tolist() == expected
    assert layout.last_token.tolist() == [0, 131, 1, 223]
    assert layout.row_request.tolist() == [0, 1, 1, 2, 3]
    assert layout.row_index.tolist() == [0, 32, 33, 1, 34]
    assert layout.row_position.tolist() == [70, 128, 192, 5, 0]
    rows = scatter_rows(np.arange(5)[:, None], layout, -1)
    assert rows[[0, 1, 32, 33, 34], 0].tolist() == [0, 3, 1, 2, 4]
    assert (rows == -1).sum() == 31


@pytest.mark.parametrize(
    "computed, query, prefill, decodes, rows",
    [([10], [64], [True], 32, 1), ([10], [2], [False], 32, 1), ([0], [65], [True], 32, 1), ([1, 1], [1, 1], [False] * 2, 1, 0)],
)
def test_layout_rejects(computed, query, prefill, decodes, rows):
    with pytest.raises(RuntimeError):
        build_mixed_layout(np.array(computed), np.array(query), np.array(prefill), decodes, rows)


def test_window_blocks_cover_every_row():
    n = window_blocks(1024, 128)
    assert n == 9
    for first, last in [(p, p) for p in range(3000)] + [(p, p + 63) for p in range(0, 3000, 64)]:
        start = max(first - 1023, 0) // 128
        assert last // 128 - start < n

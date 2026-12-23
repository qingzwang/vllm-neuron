# SPDX-License-Identifier: Apache-2.0
"""Mixed batching: one step runs decode tokens and chunked-prefill rows in the same graph.

Without it a prefill step hides the running decodes, so every admitted prompt stalls all of them. With it a step has a
fixed layout of ``B + R * ROW_TOKENS`` tokens:

* token ``i < B``: the next token of the ``i``-th decode request;
* token ``B + k * ROW_TOKENS + j``: token ``j`` of prefill row ``k``. A row holds up to ``ROW_TOKENS`` consecutive
  prompt tokens of one request; a request may own several consecutive rows of a step.

Only the block tables follow this *attention row* order (``B + R`` rows). Sampling, state updates and outputs stay one
row per request, in scheduler order.

Opt in with ``neuron_config["mixed_prefill_rows"]``, the list of compiled ``R`` values, e.g. ``[1, 2, 4]``. ``R = 0``
(decode only) is always compiled. ``num_seqs_buckets`` gives the ``B`` values and ``decode_context_length_buckets`` the
context lengths. The model must accept such steps (``supports_mixed_batch = True``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ROW_TOKENS = 64
CONFIG_KEY = "mixed_prefill_rows"


@dataclass(frozen=True)
class MixedBatchConfig:
    prefill_rows: tuple[int, ...]  # compiled R values, ascending, starting with 0

    @classmethod
    def from_neuron_config(cls, neuron_config: dict | None) -> "MixedBatchConfig | None":
        rows = (neuron_config or {}).get(CONFIG_KEY)
        if rows is None:
            return None
        if not isinstance(rows, (list, tuple)) or not rows or any(type(r) is not int or r < 1 for r in rows):
            raise ValueError(f"neuron_config.{CONFIG_KEY} must be a non-empty list of positive integers, got {rows!r}")
        return cls(prefill_rows=(0, *sorted(set(rows))))

    @property
    def max_prefill_rows(self) -> int:
        return self.prefill_rows[-1]

    def row_bucket(self, rows: int) -> int:
        """The smallest compiled R that holds ``rows``."""
        for bucket in self.prefill_rows:
            if bucket >= rows:
                return bucket
        raise RuntimeError(f"a step needs {rows} prefill rows, more than the largest compiled value {self.prefill_rows[-1]}")


def rows_for(num_tokens: int) -> int:
    return -(-num_tokens // ROW_TOKENS)


class PrefillRowBudget:
    """Prefill rows left in the step that the scheduler is building."""

    def __init__(self, rows: int):
        self.rows = rows

    def take(self, num_new_tokens: int, remaining_tokens: int) -> int:
        """Tokens to schedule for a request with ``remaining_tokens`` prompt tokens to go, at most ``num_new_tokens``.

        Only the last chunk of a prompt may end inside a row: the others are cut to whole rows, so every chunk starts
        on a row boundary.
        """
        tokens = min(num_new_tokens, remaining_tokens, self.rows * ROW_TOKENS)
        if tokens < remaining_tokens:
            tokens -= tokens % ROW_TOKENS
        self.rows -= rows_for(tokens)
        return tokens


@dataclass(frozen=True)
class MixedLayout:
    """Where the tokens and attention rows of a step go. "Active" arrays are in scheduler order."""

    decode_rows: int  # B
    prefill_rows: int  # R
    token_dest: np.ndarray  # [scheduled tokens] index of every token (requests in order, their tokens in order)
    last_token: np.ndarray  # [active] index of each request's last token
    row_request: np.ndarray  # [used rows] active request of each used attention row
    row_index: np.ndarray  # [used rows] attention row, in [0, B + R)
    row_position: np.ndarray  # [used rows] position of the row's first token

    @property
    def num_rows(self) -> int:
        return self.decode_rows + self.prefill_rows

    @property
    def num_tokens(self) -> int:
        return self.decode_rows + self.prefill_rows * ROW_TOKENS


def build_mixed_layout(
    num_computed: np.ndarray, query_lens: np.ndarray, is_prefill: np.ndarray, decode_rows: int, prefill_rows: int
) -> MixedLayout:
    """Lay out one step. Arguments are per active request; ``decode_rows`` and ``prefill_rows`` are the graph's B and R."""
    dest, last, request, index, position = [], [], [], [], []
    next_decode, next_row = 0, 0
    for i, (start, count, prefill) in enumerate(zip(num_computed.tolist(), query_lens.tolist(), is_prefill.tolist())):
        if prefill:
            if start % ROW_TOKENS:
                raise RuntimeError(f"a prefill chunk starts at token {start}, not on a {ROW_TOKENS}-token row boundary")
            first = decode_rows + next_row * ROW_TOKENS
            rows = rows_for(count)
            request += [i] * rows
            index += range(decode_rows + next_row, decode_rows + next_row + rows)
            position += range(start, start + rows * ROW_TOKENS, ROW_TOKENS)
            next_row += rows
        else:
            if count != 1:
                raise RuntimeError(f"a decode request has {count} tokens in a mixed step, expected 1")
            first = next_decode
            request.append(i)
            index.append(next_decode)
            position.append(start)
            next_decode += 1
        dest.append(np.arange(first, first + count, dtype=np.int64))
        last.append(first + count - 1)
    if next_decode > decode_rows or next_row > prefill_rows:
        raise RuntimeError(
            f"{next_decode} decode requests and {next_row} prefill rows do not fit in a graph of {decode_rows} and {prefill_rows}"
        )
    as_array = lambda values: np.asarray(values, dtype=np.int64)  # noqa: E731
    return MixedLayout(
        decode_rows=decode_rows,
        prefill_rows=prefill_rows,
        token_dest=np.concatenate(dest) if dest else as_array([]),
        last_token=as_array(last),
        row_request=as_array(request),
        row_index=as_array(index),
        row_position=as_array(position),
    )


def window_blocks(window: int, block_size: int) -> int:
    """Cache blocks that hold the sliding window of any decode token or row-aligned prefill row."""

    def span(first: int, last: int) -> int:
        return last // block_size - (first - window + 1) // block_size + 1

    decode = max(span(p, p) for p in range(window, window + block_size))
    prefill = max(span(p, p + ROW_TOKENS - 1) for p in range(window, 2 * window + block_size) if p % ROW_TOKENS == 0)
    return max(decode, prefill)


def scatter_rows(rows: np.ndarray, layout: MixedLayout, fill: int) -> np.ndarray:
    """Put per-used-row values at their attention rows; the unused rows get ``fill``."""
    out = np.full((layout.num_rows, *rows.shape[1:]), fill, dtype=rows.dtype)
    out[layout.row_index] = rows
    return out

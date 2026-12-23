# SPDX-License-Identifier: Apache-2.0
"""Paged attention for steps that mix decode tokens and prefill rows (one tensor-parallel rank, LNC 1).

A step has ``T = B + 64 * R`` tokens: ``B`` decode tokens, then ``R`` prefill rows of 64 consecutive tokens. Every
request brings its own list of cache blocks, so both kinds share one paged read path; a decode row has one token.

Cache block = 128 tokens x 1 KB, contiguous: a token's row is ``[K 512 | V 512]`` FP8, where 512 = KV heads of the rank
x head_dim (2 x 256 in the sliding layers, 1 x 512 in the global layers). The scales are constants: V is RMS-normalized,
and K is too, up to the weights of its norm (0.06 to 0.13 in every layer). The matmul needs K transposed:

* While a block fills up, K stays in this natural order, so a new token is one contiguous row. A row of the step
  has at most one such block, its *tail*, which is transposed on the Tensor engine at every read.
* The step that writes the last token of a block transposes its K half in place (four 128 x 128 tiles: row ``c``,
  column ``h * 128 + t`` holds dimension ``h * 128 + c`` of token ``t``). Reading a *full* block needs no transpose.

The position alone tells the format. Writes that a row does not need go to an out-of-range address, which the DMA skips.
The step's tokens are written first and then read back, so one request can own several prefill rows of a step.

Every matmul is FP8 x FP8 with a contraction of 256, the fastest mode of the Tensor engine:

* scores ``[128 tokens, queries]``: K of a block is the stationary operand, the few queries of the row move.
* output ``[queries, head_dim]``: the probabilities are the stationary operand, V of two blocks moves.

The probabilities thus keep the tokens on the partitions and are never transposed. Q and K are RMS-normalized, which
bounds the scores (see ``MAX_SCORE``), so the softmax needs no maximum; its sums come from a matmul with ones.
"""

from __future__ import annotations

import torch

import nki.isa as nisa
import nki.language as nl

from .common import ATTENTION_SCALE, HWDGE, P, hbm, jit, psum, sbuf

HEADS = 4  # query heads per rank
ROW = 1024  # elements of one token's cache row: K 512 | V 512
KV = 512
BLOCK_TOKENS = 128
BLOCK = BLOCK_TOKENS * ROW  # elements
PREFILL_ROW = 64  # tokens
GROUP_BLOCKS = 48  # cache blocks (1 KB per partition each) that a group of rows may hold in SBUF
HIDDEN = -1.0e9  # added to the scores of tokens that a query must not see
MAX_SCORE = 80.0  # exp() of the scores, and sums over the context, must stay finite and nonzero in FP32
Q_SCALE, K_SCALE, V_SCALE, P_SCALE = 10.0, 64.0, 8.0, 240.0  # FP8 value / value
DOUBLE = nisa.matmul_perf_mode.double_row
# HWDGE DMAs can start on two engines only. An instruction waits for all earlier ones of its engine, so while blocks are
# loading, the computation must stay off the Scalar engine.
ENGINES = (nisa.engine.scalar, nisa.engine.sync)
VECTOR = nisa.engine.vector


def _offsets(src, low: int, high: int):
    """int32 [m, n] -> SBUF, clamped. The Vector engine pass orders the DMA before the register loads."""
    raw, out = sbuf(src.shape, nl.int32), sbuf(src.shape, nl.int32)
    nisa.dma_copy(dst=raw, src=src)
    nisa.tensor_scalar(
        dst=out, data=raw, op0=nl.maximum, operand0=low, op1=nl.minimum, operand1=high, engine=VECTOR
    )
    return out


def _copy(x):
    out = sbuf(x.shape, x.dtype)
    nisa.dma_copy(dst=out, src=x)
    return out


def _load_block(dst, cache, offset, engine):
    """One cache block -> SBUF [128, 1024]."""
    src = cache.ap(pattern=[[ROW, P], [1, ROW]], offset=0, scalar_offset=offset, indirect_dim=0)
    nisa.dma_copy(dst=dst, src=src, dge_mode=HWDGE, engine=engine)


def _store_keys(cache, offset, keys, engine):
    """[128, 512] -> the K half of a block; skipped when ``offset`` is out of range."""
    dst = cache.ap(pattern=[[ROW, P], [1, KV]], offset=0, scalar_offset=offset, indirect_dim=0)
    nisa.dma_copy(dst=dst, src=keys, dge_mode=HWDGE, engine=engine, oob_mode=nisa.oob_mode.skip)


def _transposed_keys(raw, identity):
    """K of a natural-order block -> [128, 512] FP8. The transpose instruction does not take FP8; a matmul with I does."""
    t, out = psum((P, KV)), sbuf((P, KV), raw.dtype)
    for k in range(0, KV, P):
        nisa.nc_matmul(dst=t[0:P, k : k + P], stationary=raw[0:P, k : k + P], moving=identity)
    nisa.tensor_copy(dst=out, src=t, engine=VECTOR)
    return out


def _transposed(x, n: int, rows: int, dtype):
    """BF16 ``x [rows, n * 128]`` -> FP8 ``[128, n, rows]`` times ``Q_SCALE``."""
    out = sbuf((P, n, P), dtype)
    for i in range(n):
        t = psum((P, P), nl.bfloat16)
        nisa.nc_transpose(dst=t[0:P, 0:rows], data=x[0:rows, i * P : (i + 1) * P])
        nisa.tensor_scalar(dst=out[0:P, i, 0:rows], data=t[0:P, 0:rows], op0=nl.multiply, operand0=Q_SCALE)
    return out


def _store_rows(flat, offsets, kv_new, start: int, n: int):
    """Write the cache rows of the tokens ``start .. start + n``; ``offsets`` is a slice [n, 1]."""
    rows, out, where = sbuf((n, ROW), nl.bfloat16), sbuf((n, ROW), flat.dtype), sbuf((n, 1), nl.int32)
    nisa.dma_copy(dst=rows, src=kv_new[start : start + n, 0:ROW])
    nisa.dma_copy(dst=where, src=offsets)
    for c, scale in ((0, K_SCALE), (KV, V_SCALE)):
        nisa.tensor_scalar(dst=out[0:n, c : c + KV], data=rows[0:n, c : c + KV], op0=nl.multiply, operand0=scale)
    nisa.dma_copy(dst=flat.ap(pattern=[[0, n], [1, ROW]], offset=0, vector_offset=where, indirect_dim=0), src=out)


def _probabilities(scores, masks, rows: int, tokens: int, ones, dtype):
    """Softmax over all blocks: list of PSUM [128, queries] -> FP8 [128, blocks, queries], times ``P_SCALE``."""
    queries = rows * HEADS * tokens
    exps, sums = [], psum((P, queries))
    for j, s in enumerate(scores):
        masked, e = sbuf((P, queries)), sbuf((P, queries), nl.bfloat16)
        by_head = [x.reshape((P, rows, HEADS, tokens)) for x in (s, masked)]
        for h in range(HEADS):
            nisa.scalar_tensor_tensor(
                dst=by_head[1][0:P, 0:rows, h, 0:tokens], data=by_head[0][0:P, 0:rows, h, 0:tokens],
                op0=nl.multiply, operand0=1 / (Q_SCALE * K_SCALE),
                op1=nl.add, operand1=masks[j].reshape((P, rows, tokens)),
            )  # fmt: skip
        nisa.activation(dst=e, op=nl.exp, data=masked)
        nisa.nc_matmul(dst=sums, stationary=ones, moving=e, accumulate=j > 0)  # the same on every partition
        exps.append(e)
    total, inverse = sbuf((P, queries)), sbuf((P, queries))
    out = sbuf((P, len(scores), max(queries, 16)), dtype)  # the double-rate matmul needs a stride of 16 bytes
    nisa.tensor_scalar(dst=total, data=sums, op0=nl.maximum, operand0=1e-36, engine=VECTOR)  # padding may see no token
    nisa.reciprocal(dst=inverse, data=total)
    for j, e in enumerate(exps):
        nisa.scalar_tensor_tensor(
            dst=out[0:P, j, 0:queries], data=e, op0=nl.multiply, operand0=P_SCALE, op1=nl.multiply, operand1=inverse
        )
    return out


class _RowGroup:
    """Attention of ``rows`` rows with ``tokens`` tokens each, from row ``first`` of the operands.

    ``load`` and ``compute`` are separate, so that the caller can load the next group before it computes this one: the
    two groups then live in different buffers, and the DMAs overlap with the matmuls.
    """

    def __init__(self, flat, table, mask, first: int, rows: int, tokens: int, nq: int, d: int):
        """table: SBUF [NB, all rows] offsets. mask: SBUF [128, NB, all tokens]."""
        self.flat, self.table, self.first = flat, table, first
        self.masks = [mask[0:P, j, first * tokens : (first + rows) * tokens] for j in range(table.shape[0])]
        self.rows, self.tokens, self.nq, self.d = rows, tokens, nq, d

    def load(self):
        NB, rows = self.table.shape[0], self.rows
        self.pairs = [[sbuf((P, 2, ROW), self.flat.dtype) for _ in range(0, NB, 2)] for _ in range(rows)]
        self.keys = {}
        for j in range(NB):
            for r in range(rows):
                i = self.first + r
                block = self.pairs[r][j // 2][0:P, j % 2, 0:ROW]
                _load_block(block, self.flat, nisa.scalar_load(self.table[j : j + 1, i : i + 1]), ENGINES[(r + j) % 2])
                self.keys[r, j] = block[0:P, 0:KV]

    def compute(self, q, eye, ones, emit):
        """q: FP8 tiles [128, d / 128, 128] of the queries, which are ordered by (row, query head, token).

        ``emit(row, first query, PSUM)`` stores an output tile: [128, d], or all KV heads of the row side by side if they
        have fewer queries.
        """
        NB, rows, tokens, nq, d, dims = self.table.shape[0], self.rows, self.tokens, self.nq, self.d, self.d // P
        for r in range(rows):
            self.keys[r, 0] = _transposed_keys(self.keys[r, 0], eye)

        # (row, KV head, first query, number of queries) per matmul, at most 128 queries.
        parts = [
            (r, h, c, min(P, nq * tokens))
            for r in range(rows)
            for h in range(HEADS // nq)
            for c in range((r * HEADS + h * nq) * tokens, (r * HEADS + (h + 1) * nq) * tokens, P)
        ]
        scores = []
        for j in range(NB):
            scores.append(psum((P, rows * HEADS * tokens)))
            for r, h, c, n in parts:
                k = self.keys[r, j].reshape((P, KV // P, P))
                for i in range(0, dims, 2):
                    nisa.nc_matmul(
                        dst=scores[j][0:P, c : c + n], stationary=k[0:P, h * dims + i : h * dims + i + 2, 0:P],
                        moving=q[c // P][0:P, i : i + 2, c % P : c % P + n], accumulate=i > 0, perf_mode=DOUBLE,
                    )  # fmt: skip
        p = _probabilities(scores, self.masks, rows, tokens, ones, self.flat.dtype)
        for r, h, c, n in parts:
            if h == 0 or n == P:
                whole = psum((n, KV if n < P else d))
            out = whole[0:n, h * d : (h + 1) * d] if n < P else whole
            for j in range(0, NB, 2):
                v = self.pairs[r][j // 2][0:P, 0:2, KV + h * d : KV + (h + 1) * d]
                if j + 1 < NB:
                    nisa.nc_matmul(
                        dst=out, stationary=p[0:P, j : j + 2, c : c + n], moving=v, accumulate=j > 0, perf_mode=DOUBLE
                    )
                else:
                    nisa.nc_matmul(dst=out, stationary=p[0:P, j, c : c + n], moving=v[0:P, 0, 0:d], accumulate=j > 0)
            if n == P:
                emit(r, c, out)
            elif h == HEADS // nq - 1:
                emit(r, c, whole)


def gemma4_attention(
    q, kv_new, cache, table_d, table_p, turn_d, turn_p, write_d, write_p, mask_d, mask_p, constants, nq
):
    """Attention over the paged cache, and the cache write of the step's tokens (in place).

    Args (``mask_operands`` and ``cache_operands`` build the index operands; offsets count elements):
        q: [T, 4 * d] BF16, query heads grouped by KV head. kv_new: [T, 1024] BF16 cache rows of the step's tokens.
        cache: [N, 128, 1024] FP8.
        table_d [NB, B], table_p [NB + 1, R]: cache blocks of every decode / prefill row: the tail, then the full ones.
        turn_d [1, B], turn_p [1, R]: block that the row completes, or out of range.
        write_d [B, 1], write_p [64 * R, 1]: where the cache rows of the tokens go.
        mask_d [128, NB, B], mask_p [128, NB + 1, 64 * R]: BF16, 0 where the token may see that token of the block.
        constants: [2, 128, 128] BF16, identity and ones. nq: query heads per KV head.
    The ``*_p`` operands are None when R = 0.

    Returns the attention output [T, 4 * d] BF16, times ``ATTENTION_SCALE``, and the cache.
    """
    T, D = q.shape
    d, dims = D // HEADS, D // HEADS // P
    N, NB, B = cache.shape[0], table_d.shape[0], table_d.shape[1]
    R = table_p.shape[1] if table_p is not None else 0
    end = N * BLOCK
    flat = cache.reshape((end, 1))
    out = hbm((T, D))
    q_flat, out_flat = q.reshape((T * HEADS, d)), out.reshape((T * HEADS, d))
    eye, ones = sbuf((P, P), nl.bfloat16), sbuf((P, P), nl.bfloat16)
    nisa.dma_copy(dst=eye, src=constants[0, 0:P, 0:P])
    nisa.dma_copy(dst=ones, src=constants[1, 0:P, 0:P])
    # Small operands go first. Behind the block loads, their DMAs would wait for the whole queue.
    turn_d, table_d = _offsets(turn_d, 0, end), _offsets(table_d, 0, end - BLOCK)
    mask_d = _copy(mask_d)
    if R:
        table_p, mask_p = _offsets(table_p, 0, end - BLOCK), _copy(mask_p)
    queries = []
    for i in range(0, B * HEADS, P):
        x = sbuf((P, d), nl.bfloat16)
        nisa.dma_copy(dst=x, src=q_flat[i : i + P, 0:d])
        queries.append(_transposed(x, dims, P, cache.dtype))
    for t0 in range(0, B, P):
        _store_rows(flat, write_d[t0 : min(t0 + P, B), 0:1], kv_new, t0, min(P, B - t0))
    for r in range(R):
        t0 = r * PREFILL_ROW
        _store_rows(flat, write_p[t0 : t0 + PREFILL_ROW, 0:1], kv_new, B + t0, PREFILL_ROW)

    if R:
        # Transpose the blocks that become full first: several rows of a request may read them.
        source, target = _offsets(turn_p, 0, end - BLOCK), _offsets(turn_p, 0, end)
        for r in range(R):
            block = sbuf((P, ROW), cache.dtype)
            _load_block(block, flat, nisa.scalar_load(source[0:1, r : r + 1]), ENGINES[r % 2])
            _store_keys(flat, nisa.scalar_load(target[0:1, r : r + 1]), _transposed_keys(block, eye), ENGINES[r % 2])

    def decode(group):
        """A group of rows shares the softmax instructions."""
        rows, start = group.rows, group.first * HEADS
        result = sbuf((nq, rows, KV), nl.bfloat16)
        q = [x[0:P, 0:dims, start % P :] for x in queries[start // P : (start + rows * HEADS + P - 1) // P]]

        def emit(r, _, x):
            nisa.tensor_scalar(
                dst=result[0:nq, r, 0:KV], data=x, op0=nl.multiply, operand0=ATTENTION_SCALE / (P_SCALE * V_SCALE), engine=VECTOR
            )

        group.compute(q, eye, ones, emit)
        nisa.dma_copy(
            dst=out_flat.ap(pattern=[[d, nq], [D, rows], [nq * d, KV // d], [1, d]], offset=start * d),
            src=result.reshape((nq, rows, KV // d, d)),
        )

    def prefill(group):
        """The queries of the row are ordered by head; 128 of them are two heads x 64 tokens."""

        def rows_of(x, head):
            offset = ((B + group.first * PREFILL_ROW) * HEADS + head) * d
            return x.ap(pattern=[[D, PREFILL_ROW], [1, d]], offset=offset)

        q_tiles = []
        for h in range(0, HEADS, 2):
            x = sbuf((P, d), nl.bfloat16)
            for i in range(2):
                nisa.dma_copy(dst=x[i * PREFILL_ROW : (i + 1) * PREFILL_ROW, 0:d], src=rows_of(q_flat, h + i))
            q_tiles.append(_transposed(x, dims, P, cache.dtype))

        def emit(_, c, x):
            y = sbuf((P, d), nl.bfloat16)
            nisa.tensor_scalar(dst=y, data=x, op0=nl.multiply, operand0=ATTENTION_SCALE / (P_SCALE * V_SCALE), engine=VECTOR)
            for i in range(2):
                nisa.dma_copy(
                    dst=rows_of(out_flat, c // PREFILL_ROW + i), src=y[i * PREFILL_ROW : (i + 1) * PREFILL_ROW, 0:d]
                )

        group.compute(q_tiles, eye, ones, emit)

    rows = 32
    while rows > 1 and rows * NB > GROUP_BLOCKS:
        rows //= 2
    groups = [(decode, _RowGroup(flat, table_d, mask_d, i, rows, 1, nq, d)) for i in range(0, B, rows)]
    groups += [(prefill, _RowGroup(flat, table_p, mask_p, r, 1, PREFILL_ROW, nq, d)) for r in range(R)]
    groups[0][1].load()
    for i, (run, group) in enumerate(groups):
        if i + 1 < len(groups):
            groups[i + 1][1].load()
        run(group)
    # Transpose the blocks that decode tokens completed. Earlier, these DMAs would wait behind the block loads, and with
    # them everything that reuses their buffers.
    for _, group in groups[: B // rows]:
        for r in range(rows):
            i = group.first + r
            _store_keys(flat, nisa.scalar_load(turn_d[0:1, i : i + 1]), group.keys[r, 0], ENGINES[r % 2])
    return out, cache


attention_kernel = jit(gemma4_attention)


def attention_constants() -> torch.Tensor:
    return torch.stack([torch.eye(P), torch.ones(P, P)]).to(torch.bfloat16)


def _completed(positions: torch.Tensor, num_decode: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row, whether this step writes the last token of the row's block: (by this row, by this row or the next one).

    A prefill row of 64 tokens completes a block when it is the second half of the block and has no padding (padding has
    position 0). The first half then belongs to a completed block too, if both are in this step.
    """
    decode = (positions[:num_decode] & 127) == 127
    rows = positions[num_decode:].view(-1, PREFILL_ROW)
    second = ((rows[:, 0] & 127) == 64) & (rows[:, 63] == rows[:, 0] + 63)
    return torch.cat([decode, second]), second


def mask_operands(
    positions: torch.Tensor, block_ids: torch.Tensor, num_decode: int, num_blocks: int, window: int | None
) -> dict:
    """``mask_d`` and ``mask_p`` of ``gemma4_attention`` (traceable), the same for every layer with this window.

    Args:
        positions: [T] int32 token positions, relative to the first block of the token's row. Padding: 0.
        block_ids: [B + R] cache block of every row's first token.
        num_decode: B. num_blocks: blocks per row (NB). window: sliding window size, or None.
    """

    def mask(position, blocks: int, tail_start, full_end):
        """Entry 0 is the tail, which starts at ``tail_start``; entry j is block j - 1, visible before ``full_end``."""
        token = torch.arange(BLOCK_TOKENS, dtype=torch.int32, device=positions.device)
        tail = token.view(-1, 1) + tail_start.view(1, -1) <= position.view(1, -1)
        full = torch.arange(blocks * BLOCK_TOKENS, dtype=torch.int32, device=positions.device).view(blocks, -1, 1)
        seen = (full < full_end.view(1, 1, -1)) & (full <= position.view(1, 1, -1))
        if window is not None:
            seen = seen & (full > position.view(1, 1, -1) - window)
        seen = torch.cat([tail[None], seen]).transpose(0, 1)
        return torch.where(seen, 0.0, HIDDEN).to(torch.bfloat16).contiguous()

    decode = positions[:num_decode]
    start = (decode >> 7) * BLOCK_TOKENS
    ops = dict(mask_d=mask(decode, num_blocks - 1, start, start), mask_p=None)
    if positions.shape[0] > num_decode:
        rows = positions[num_decode:].view(-1, PREFILL_ROW)
        done = _prefill_block_is_full(positions, block_ids, num_decode).view(-1, 1)
        start = (rows[:, :1] >> 7) * BLOCK_TOKENS
        beyond = num_blocks * BLOCK_TOKENS
        tail_start = torch.where(done, beyond, start).expand_as(rows).reshape(-1)
        full_end = torch.where(done, beyond, start).expand_as(rows).reshape(-1)
        ops["mask_p"] = mask(rows.reshape(-1), num_blocks, tail_start, full_end)
    return ops


def _prefill_block_is_full(positions, block_ids, num_decode: int) -> torch.Tensor:
    """[R] whether the block of each prefill row is full after this step's writes."""
    _, second = _completed(positions, num_decode)
    blocks = block_ids[num_decode:]
    next_second = torch.cat([second[1:], torch.zeros_like(second[:1])])
    next_block = torch.cat([blocks[1:], torch.zeros_like(blocks[:1])])
    return second | (next_second & (next_block == blocks))


def first_blocks(table: torch.Tensor, positions: torch.Tensor, num_decode: int) -> torch.Tensor:
    """[B + R] cache block of every row's first token."""
    first = torch.cat([positions[:num_decode], positions[num_decode:].view(-1, PREFILL_ROW)[:, 0]])
    return torch.gather(table.to(torch.int32), 1, (first >> 7).view(-1, 1).to(torch.int64)).view(-1)


def first_blocks(table: torch.Tensor, positions: torch.Tensor, num_decode: int) -> torch.Tensor:
    """[B + R] cache block of every row's first token."""
    first = torch.cat([positions[:num_decode], positions[num_decode:].view(-1, PREFILL_ROW)[:, 0]])
    return torch.gather(table.to(torch.int32), 1, (first >> 7).view(-1, 1).to(torch.int64)).view(-1)


def cache_operands(table: torch.Tensor, positions: torch.Tensor, num_decode: int, num_blocks: int) -> dict:
    """Cache offsets of ``gemma4_attention`` (traceable) for the layers of one cache group.

    Args:
        table: [B + R, NB] int32 cache block ids per row; unused entries must be valid ids (they are masked).
        positions, num_decode: as in ``mask_operands``. num_blocks: N of the cache.
    """
    B, nowhere = num_decode, num_blocks * BLOCK
    full = table.to(torch.int32) * BLOCK
    tail = first_blocks(table, positions, B) * BLOCK
    turns, _ = _completed(positions, B)
    turn = torch.where(turns, tail, nowhere).to(torch.int32).view(1, -1)
    ops = dict(
        table_d=torch.cat([tail[:B].view(1, -1), full[:B, :-1].t()]).contiguous(),
        turn_d=turn[:, :B],
        write_d=(tail[:B] + (positions[:B] & 127) * ROW).view(-1, 1),
        table_p=None, turn_p=None, write_p=None,
    )  # fmt: skip
    if table.shape[0] > B:
        first = positions[B:].view(-1, PREFILL_ROW)[:, :1]
        rows = tail[B:].view(-1, 1) + (first & 127) * ROW
        rows = rows + torch.arange(PREFILL_ROW, dtype=torch.int32, device=table.device).view(1, -1) * ROW
        ops.update(
            table_p=torch.cat([tail[B:].view(1, -1), full[B:].t()]).contiguous(),
            turn_p=turn[:, B:],
            write_p=rows.reshape(-1, 1),
        )
    return ops

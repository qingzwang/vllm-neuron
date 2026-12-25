# SPDX-License-Identifier: Apache-2.0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prefill indexer of the sparse attention: the best ``TOP_K`` keys of each query row.

The kernel runs on one Trn2 LNC2 NeuronCore pair (two programs). For each
query row it scores every key of the valid causal prefix and returns the
positions of the ``TOP_K`` keys with the largest scores.

Contract
    ``q_idx`` BF16 ``[Qi, 32, 128]`` (the RoPE-applied indexer queries),
    ``k_idx_global`` FP8 E4M3 ``[Kpad, 128]`` (the CP-gathered indexer keys in
    absolute order, scale 1), ``weights_normalized`` FP32 ``[Qi, 32]`` (the
    signed head weights), ``query_positions`` INT32 ``[Qi]``, ``query_valid``
    INT32 ``[Qi]`` (exactly 0 or 1), ``valid_context_size`` INT32 ``[1]``
    (the runtime count ``Kvalid`` of valid keys) and ``query_lower`` INT32
    ``[Qi]`` (the first eligible key of each row: the start of the row's
    sequence in a packed step, else 0). The result is INT32 ``[Qi, TOP_K]``.
    ``Qi`` is a multiple of 128 (one query tile). An early row
    (``qpos - lower < TOP_K``) and an invalid row get the canonical
    ``lower + 0 .. TOP_K - 1``.

Score
    ``score(q, k) = sum_h w[q, h] * relu(q_h . k / sqrt(128))`` in FP32. A key
    is eligible when its position is at least ``lower`` and at most
    ``min(qpos, Kvalid - 1)``.

Algorithm
    1. The two programs share the key tiles of 4096 keys: program ``p`` scans
       the tiles ``T - p, T - p - 2, ...`` (newest first), where ``T`` is the
       tile of the newest eligible key of the query tile.
    2. Pass 1 loads the FP8 keys of a tile, transposes them on the PE and
       converts them to BF16 on the scalar engine (exact). Then it scores the
       two halves of the tile head by head: four matmuls into one FP32 PSUM
       group, one relu with the scale, one multiply-add. It masks the
       ineligible keys to ``-inf`` and writes the tile to an HBM scratch as
       BF16. The runtime loop processes four tiles in each iteration, then at
       most one pair and one single tile. Each tile position of the loop body
       has its own address scalars and registers, so a tile does not wait for
       the key DMAs of the tile before it.
    3. Stage 1: for each group of 8 query rows and each segment of 32768
       keys, one GpSimd ``nisa.topk`` call selects the top-``TOP_K`` BF16 values of
       each row. Program merge: one ``nisa.topk`` call per row group takes the
       top-``TOP_K`` of the segment results. The two programs exchange the results
       of the rows that the other program owns, and a last ``nisa.topk`` call
       per owned row group gives the final ``TOP_K`` keys. A PE broadcast and
       ``nc_n_gather`` look up the position of each winner.

Precision
    The selection ranks BF16 values. The selected value multiset is the exact
    top-``TOP_K`` multiset of the BF16 scores of the row. Keys that are within one
    BF16 step of the last score can differ from an exact FP32 top-k. Among
    equal BF16 values, each ``nisa.topk`` call takes the lowest slots. The
    order of the positions in a row is not the score order. Every
    ``nisa.topk`` call has ``n <= 32768``: on device, a source with many equal
    values and a larger ``n`` gave a GpSimd exception.
"""

import math

import nki
import nki.isa as nisa
import nki.language as nl

from deepseek_v41_neuron.pf.kernels.lnc import sync_inputs
import numpy as np

from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import div_ceil
from nkilib.core.utils.stream_shuffle_broadcast import stream_shuffle_broadcast

# =============================================================================
# Geometry
# =============================================================================

P_MAX = 128
#: Query rows of one query tile. ``Qi`` must be a multiple of this.
QUERY_TILE = P_MAX
NUM_HEADS = 32
HEAD_DIM = 128
QUERY_ROW_WIDTH = NUM_HEADS * HEAD_DIM
# Twice the 512 keys that the attention takes: nisa.topk ranks BF16 values, and the caller picks the 512 from these in
# FP32, ties by the lowest position.
TOP_K = 1024
KEY_TILE_SIZE = 4096
KEY_TILE_SHIFT = 12
KEY_CHUNK_SIZE = 128
MATMUL_TILE_SIZE = 512
SCORE_GROUP_SIZE = 2048
MAX_CONTEXT_SIZE = 1 << 20
LNC_PROGRAMS = 2
LNC_CONTEXT_STRIDE = LNC_PROGRAMS * KEY_TILE_SIZE
PEER_LAYOUT_ROW_START = P_MAX // LNC_PROGRAMS
DYNAMIC_KEY_DMA_KEYS = 1024
SCRATCH_DMA_ENGINE = nisa.engine.sync
INV_SQRT_HEAD_DIM = 1.0 / math.sqrt(HEAD_DIM)
FP32_MIN = float(np.finfo(np.float32).min)
# Relu buffers of the head-by-head scoring.
SCORE_RELU_BUFFERS = 3

# Partitions of one top-k row (one GpSimd core) and rows per call.
SNAKE = 16
GROUP_ROWS = P_MAX // SNAKE
ROW_GROUPS = P_MAX // GROUP_ROWS
OWNED_GROUPS = ROW_GROUPS // LNC_PROGRAMS
# Keys of one stage-1 call per row. Keep every call at n <= 32768.
SEGMENT_TILES = 8
SEGMENT_KEYS = SEGMENT_TILES * KEY_TILE_SIZE
CHUNK_KEYS = SEGMENT_KEYS // SNAKE
# Columns of one top-2048 result in the snake layout.
RESULT_COLUMNS = TOP_K // SNAKE
# Segments per program at Kpad = 2^20. The program merge ranks
# MAX_SEGMENTS * TOP_K = 32768 slots.
MAX_SEGMENTS = 16
MERGE_SLOTS = MAX_SEGMENTS * TOP_K
FINAL_SLOTS = LNC_PROGRAMS * TOP_K
# A finite BF16 value below every score: the value of an empty candidate
# slot and of a scratch tile after the last tile. A masked key is -inf.
NEG_FILL = -3.0e38
CANDIDATE_PIPE_VALUES = 0
CANDIDATE_PIPE_POSITIONS = 1
LOOKUP_WIDTH = 512

# Key tiles in one iteration of the main pass-1 loop. A pair loop and a
# single-tile loop (each at most one iteration) process the remaining tiles.
BODY_TILES = 4
# DMA name suffix of each tile position of the three pass-1 loops.
LOOP_SUFFIXES = {4: ("", "_b", "_c", "_d"), 2: ("_pa", "_pb"), 1: ("_t",)}
# INT32 columns between the address scalars of two tile positions (64 bytes).
SCALAR_SPACING = 16

KERNEL_NAME = "dsv41_indexer_prefill_topk"


# =============================================================================
# Kernel
# =============================================================================


@nki.jit
def indexer_prefill_topk(
    q_idx: nl.NkiTensor,
    k_idx_global: nl.NkiTensor,
    weights_normalized: nl.NkiTensor,
    query_positions: nl.NkiTensor,
    query_valid: nl.NkiTensor,
    valid_context_size: nl.NkiTensor,
    query_lower: nl.NkiTensor,
) -> nl.NkiTensor:
    """Select the top-2048 key positions of each query row (LNC2, Trn2).

    Args:
        q_idx: BF16 ``[Qi, 32, 128]`` projected, RoPE-applied queries.
        k_idx_global: FP8 E4M3 ``[Kpad, 128]`` CP-gathered keys in absolute order.
        weights_normalized: FP32 ``[Qi, 32]`` signed head weights.
        query_positions: INT32 ``[Qi]`` absolute query positions.
        query_valid: INT32 ``[Qi]`` values, exactly zero or one.
        valid_context_size: INT32 ``[1]`` runtime Kvalid prefix.
        query_lower: INT32 ``[Qi]`` first eligible key of each row.

    Returns:
        INT32 ``[Qi, 2048]`` key positions. Early and invalid rows get
        ``lower + 0 .. 2047``.

    Example:
        >>> # positions = indexer_prefill_topk[2](q, k8, w, qpos, qvalid, kvalid, qlow)
    """
    _validate_inputs(
        q_idx,
        k_idx_global,
        weights_normalized,
        query_positions,
        query_valid,
        valid_context_size,
    )
    kernel_assert(
        query_lower.shape == (q_idx.shape[0],),
        f"query_lower must have shape {(q_idx.shape[0],)}, got {query_lower.shape}",
    )
    kernel_assert(
        query_lower.dtype == nl.int32,
        f"query_lower must be int32, got {query_lower.dtype}",
    )
    name = KERNEL_NAME
    query_size = q_idx.shape[0]
    kernel_assert(
        nl.program_ndim() == 1 and nl.num_programs(axes=0) == LNC_PROGRAMS,
        f"{name} requires a one-dimensional LNC2 launch",
    )
    kernel_assert(
        nisa.get_nc_version() == nisa.nc_version.gen3, f"{name} targets Trn2/gen3"
    )
    kernel_assert(
        query_size % P_MAX == 0,
        f"{name} needs Qi to be a multiple of {P_MAX}, got {query_size}. Pad the query rows to full query tiles.",
    )
    key_storage = k_idx_global.shape[0]
    program_tiles = max(div_ceil(key_storage, LNC_CONTEXT_STRIDE), 1)
    segments = div_ceil(program_tiles, SEGMENT_TILES)
    kernel_assert(
        segments <= MAX_SEGMENTS,
        f"{name} supports Kpad <= {MAX_SEGMENTS * SEGMENT_KEYS * LNC_PROGRAMS}, got {key_storage}",
    )
    program_id = nl.program_id(0)
    sync_inputs(q_idx, k_idx_global, weights_normalized, query_positions, query_valid, valid_context_size, query_lower)
    output = nl.ndarray((query_size, TOP_K), dtype=nl.int32, buffer=nl.shared_hbm, name="indexer_output")

    scratch = nl.ndarray(
        (segments * P_MAX, SEGMENT_KEYS), dtype=nl.bfloat16, buffer=nl.private_hbm, name="indexer_scratch")
    cand_values_hbm = nl.ndarray(
        (ROW_GROUPS * P_MAX, MERGE_SLOTS // SNAKE),
        dtype=nl.bfloat16,
        buffer=nl.private_hbm, name="indexer_cand_values_hbm")
    cand_positions_hbm = nl.ndarray(
        (ROW_GROUPS * P_MAX, MERGE_SLOTS // SNAKE),
        dtype=nl.float32,
        buffer=nl.private_hbm, name="indexer_cand_positions_hbm")

    q_flat = q_idx.reshape((query_size, QUERY_ROW_WIDTH))
    query_positions_2d = query_positions.reshape((query_size, 1))
    query_valid_2d = query_valid.reshape((query_size, 1))
    query_lower_2d = query_lower.reshape((query_size, 1))
    valid_context_size_i32 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=valid_context_size_i32,
        src=valid_context_size.reshape((1, 1)),
        dge_mode=nisa.dge_mode.hwdge,
        name=f"{name}_valid_context_size",
    )
    consts = _constants()

    query_row_offset = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=query_row_offset, value=0)
    query_row_register = nisa.register_alloc()
    tile_count_sbuf = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=tile_count_sbuf, value=query_size // P_MAX)
    tile_count_register = nisa.register_alloc()
    nisa.register_load(dst=tile_count_register, src=tile_count_sbuf)

    def _query_tile(_):
        _process_query_tile(
            q_flat=q_flat,
            k=k_idx_global,
            weights=weights_normalized,
            query_positions_2d=query_positions_2d,
            query_valid_2d=query_valid_2d,
            query_lower_2d=query_lower_2d,
            output=output,
            query_row_offset=query_row_offset,
            query_row_register=query_row_register,
            program_id=program_id,
            valid_context_size_i32=valid_context_size_i32,
            scratch=scratch,
            cand_values_hbm=cand_values_hbm,
            cand_positions_hbm=cand_positions_hbm,
            consts=consts,
            name=name,
        )
        nisa.tensor_scalar(
            dst=query_row_offset, data=query_row_offset, op0=nl.add, operand0=P_MAX
        )

    nl.fori_loop(0, tile_count_register, _query_tile, step=1)
    nisa.core_barrier(output, (0, 1))  # LNC2: programs write interleaved owned rows; sync before returning
    return output


def _validate_inputs(
    q: nl.NkiTensor,
    k: nl.NkiTensor,
    weights: nl.NkiTensor,
    query_positions: nl.NkiTensor,
    query_valid: nl.NkiTensor,
    valid_context_size: nl.NkiTensor,
) -> None:
    """Check the shapes and dtypes of the kernel contract."""
    kernel_assert(len(q.shape) == 3, f"q must be rank 3, got shape {q.shape}")
    kernel_assert(
        q.shape[1] == NUM_HEADS, f"q must have {NUM_HEADS} heads, got {q.shape[1]}"
    )
    kernel_assert(
        q.shape[2] == HEAD_DIM, f"q head dimension must be {HEAD_DIM}, got {q.shape[2]}"
    )
    kernel_assert(q.dtype == nl.bfloat16, f"q must be bfloat16, got {q.dtype}")
    kernel_assert(len(k.shape) == 2, f"k must be rank 2, got shape {k.shape}")
    kernel_assert(
        k.shape[1] == HEAD_DIM, f"k head dimension must be {HEAD_DIM}, got {k.shape[1]}"
    )
    # On Trn2 the NKI input boundary gives a torch.float8_e4m3fn tensor as
    # nl.float8_e4m3. For |x| <= 240 the two formats have the same bytes.
    kernel_assert(k.dtype in (nl.float8_e4m3, nl.bfloat16), f"k must be float8_e4m3 or bfloat16, got {k.dtype}")
    kernel_assert(
        k.shape[0] >= KEY_TILE_SIZE,
        f"padded K storage must contain at least {KEY_TILE_SIZE} rows, got {k.shape[0]}",
    )
    kernel_assert(
        k.shape[0] % KEY_TILE_SIZE == 0,
        f"padded K storage must be {KEY_TILE_SIZE}-row aligned, got {k.shape[0]}",
    )
    kernel_assert(
        k.shape[0] <= MAX_CONTEXT_SIZE,
        f"K must be <= {MAX_CONTEXT_SIZE}, got {k.shape[0]}",
    )
    kernel_assert(
        weights.shape == (q.shape[0], NUM_HEADS),
        f"weights must have shape {(q.shape[0], NUM_HEADS)}, got {weights.shape}",
    )
    kernel_assert(
        weights.dtype == nl.float32, f"weights must be float32, got {weights.dtype}"
    )
    kernel_assert(
        query_positions.shape == (q.shape[0],),
        f"query_positions must have shape {(q.shape[0],)}, got {query_positions.shape}",
    )
    kernel_assert(
        query_positions.dtype == nl.int32,
        f"query_positions must be int32, got {query_positions.dtype}",
    )
    kernel_assert(
        query_valid.shape == (q.shape[0],),
        f"query_valid must have shape {(q.shape[0],)}, got {query_valid.shape}",
    )
    kernel_assert(
        query_valid.dtype == nl.int32,
        f"query_valid must be int32, got {query_valid.dtype}",
    )
    kernel_assert(
        valid_context_size.shape == (1,),
        f"valid_context_size must have shape (1,), got {valid_context_size.shape}",
    )
    kernel_assert(
        valid_context_size.dtype == nl.int32,
        f"valid_context_size must be int32, got {valid_context_size.dtype}",
    )


def _constants():
    """Loop-invariant SBUF tiles of the selection and of the lookups."""
    c = {}
    # lane16[k, q] = (k % 16 == q), FP32 and BF16.
    lane = nl.ndarray((P_MAX, SNAKE), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=lane, pattern=[[1, SNAKE]], offset=0, channel_multiplier=0)
    part_u = nl.ndarray((P_MAX, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.iota(dst=part_u, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=part_u, data=part_u, op0=nl.bitwise_and, operand0=SNAKE - 1)
    part16 = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=part16, src=part_u, engine=nisa.vector_engine)
    lane16 = nl.ndarray((P_MAX, SNAKE), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lane16, data=lane, op0=nl.equal, operand0=part16)
    lane16_bf = nl.ndarray((P_MAX, SNAKE), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=lane16_bf, src=lane16, engine=nisa.vector_engine)
    # ones_blk[k, m] = (k // 16 == m // 16): the sum over the 16 partitions
    # of a row, written to every partition of the row.
    blk_k = nl.ndarray((P_MAX, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.iota(dst=blk_k, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=blk_k, data=blk_k, op0=nl.right_shift, operand0=4)
    blk_kf = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=blk_kf, src=blk_k, engine=nisa.vector_engine)
    blk_m = nl.ndarray((P_MAX, P_MAX), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.iota(dst=blk_m, pattern=[[1, P_MAX]], offset=0, channel_multiplier=0)
    nisa.tensor_scalar(dst=blk_m, data=blk_m, op0=nl.right_shift, operand0=4)
    blk_mf = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=blk_mf, src=blk_m, engine=nisa.vector_engine)
    ones_blk = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ones_blk, data=blk_mf, op0=nl.equal, operand0=blk_kf)
    ones_blk_bf = nl.ndarray((P_MAX, P_MAX), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ones_blk_bf, src=ones_blk, engine=nisa.vector_engine)
    # sum_rows[k, g] = (k // 16 == g): the sum over the 16 partitions of row g,
    # written to partition g.
    group_iota = nl.ndarray((P_MAX, GROUP_ROWS), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=group_iota, pattern=[[1, GROUP_ROWS]], offset=0, channel_multiplier=0)
    sum_rows = nl.ndarray((P_MAX, GROUP_ROWS), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sum_rows, data=group_iota, op0=nl.equal, operand0=blk_kf)
    # snake_index[16 g + q, c] = 16 c + q: the column of winner (q, c) in a
    # row layout of 2048 winners.
    snake_index = nl.ndarray((P_MAX, RESULT_COLUMNS), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.iota(
        dst=snake_index,
        pattern=[[SNAKE, RESULT_COLUMNS]],
        offset=0,
        channel_multiplier=0,
    )
    nisa.tensor_tensor(
        dst=snake_index,
        data1=snake_index,
        data2=part_u.ap(
            pattern=[[part_u.strides[0], P_MAX], [0, RESULT_COLUMNS]], offset=0
        ),
        op=nl.add,
    )
    c.update(
        part16=part16,
        lane16=lane16,
        lane16_bf=lane16_bf,
        ones_blk=ones_blk,
        ones_blk_bf=ones_blk_bf,
        sum_rows=sum_rows,
        snake_index=snake_index,
    )
    return c


# =============================================================================
# One query tile
# =============================================================================


def _process_query_tile(
    q_flat: nl.NkiTensor,
    k: nl.NkiTensor,
    weights: nl.NkiTensor,
    query_positions_2d: nl.NkiTensor,
    query_valid_2d: nl.NkiTensor,
    query_lower_2d: nl.NkiTensor,
    output: nl.NkiTensor,
    query_row_offset: nl.NkiTensor,
    query_row_register,
    program_id: int,
    valid_context_size_i32: nl.NkiTensor,
    scratch: nl.NkiTensor,
    cand_values_hbm: nl.NkiTensor,
    cand_positions_hbm: nl.NkiTensor,
    consts: dict,
    name: str,
) -> None:
    """Load one query tile, run pass 1 and the selection, and write the owned rows."""
    nisa.register_load(dst=query_row_register, src=query_row_offset)
    rows = P_MAX
    owned = P_MAX // LNC_PROGRAMS
    if program_id == 0:
        owned_input_row_start, peer_input_row_start = 0, owned
    else:
        owned_input_row_start, peer_input_row_start = owned, 0

    q_transposed = nl.ndarray(
        (HEAD_DIM, NUM_HEADS, rows), dtype=nl.bfloat16, buffer=nl.sbuf
    )
    for input_start, output_start, tag in (
        (owned_input_row_start, 0, "owned"),
        (peer_input_row_start, PEER_LAYOUT_ROW_START, "peer"),
    ):
        _load_query_group(
            q_transposed=q_transposed,
            q_flat=q_flat,
            query_row_offset=query_row_register,
            input_row_start=input_start,
            output_row_start=output_start,
            row_count=owned,
            dma_name_prefix=f"{name}_{tag}",
        )
    weights_sbuf = nl.ndarray((rows, NUM_HEADS), dtype=nl.float32, buffer=nl.sbuf)
    query_positions_i32 = nl.ndarray((rows, 1), dtype=nl.int32, buffer=nl.sbuf)
    query_valid_i32 = nl.ndarray((rows, 1), dtype=nl.int32, buffer=nl.sbuf)
    query_lower_i32 = nl.ndarray((rows, 1), dtype=nl.int32, buffer=nl.sbuf)
    for dst, src, width, tag in (
        (weights_sbuf, weights, NUM_HEADS, "weights"),
        (query_positions_i32, query_positions_2d, 1, "positions"),
        (query_valid_i32, query_valid_2d, 1, "valid"),
        (query_lower_i32, query_lower_2d, 1, "lower"),
    ):
        for input_start, output_start, side in (
            (owned_input_row_start, 0, "owned"),
            (peer_input_row_start, PEER_LAYOUT_ROW_START, "peer"),
        ):
            _load_query_metadata_group(
                dst=dst,
                src=src,
                query_row_offset=query_row_register,
                input_row_start=input_start,
                output_row_start=output_start,
                row_count=owned,
                row_width=width,
                dma_name=f"{name}_{side}_{tag}",
            )
    row_state = _row_state(
        query_positions_i32=query_positions_i32,
        query_valid_i32=query_valid_i32,
        query_lower_i32=query_lower_i32,
        valid_context_size_i32=valid_context_size_i32,
        rows=rows,
    )
    bound_f32 = row_state[0:rows, 0:1]
    lower_f32 = row_state[0:rows, 2:3]
    tiles = _pass1(
        k=k,
        q_transposed=q_transposed,
        weights_sbuf=weights_sbuf,
        bound_f32=bound_f32,
        lower_f32=lower_f32,
        rows=rows,
        program_id=program_id,
        scratch=scratch,
        name=name,
    )
    final_i32 = _select(
        tiles=tiles,
        scratch=scratch,
        cand_values_hbm=cand_values_hbm,
        cand_positions_hbm=cand_positions_hbm,
        program_id=program_id,
        consts=consts,
        name=name,
    )
    _write_owned_rows(
        final_i32=final_i32,
        row_state=row_state,
        output=output,
        query_row_offset=query_row_register,
        program_id=program_id,
        name=name,
    )


def _load_query_group(
    q_transposed: nl.NkiTensor,
    q_flat: nl.NkiTensor,
    query_row_offset,
    input_row_start: int,
    output_row_start: int,
    row_count: int,
    dma_name_prefix: str,
) -> None:
    """Load one contiguous HBM row group into an aligned SBUF row group."""
    if row_count == 0:
        return
    for head_idx in range(NUM_HEADS):
        q_head = nl.ndarray((row_count, HEAD_DIM), dtype=nl.bfloat16, buffer=nl.sbuf)
        q_head_hbm_view = q_flat.ap(
            pattern=[[QUERY_ROW_WIDTH, row_count], [1, HEAD_DIM]],
            offset=input_row_start * QUERY_ROW_WIDTH + head_idx * HEAD_DIM,
            scalar_offset=query_row_offset,
            indirect_dim=0,
        )
        nisa.dma_copy(
            dst=q_head,
            src=q_head_hbm_view,
            dge_mode=nisa.dge_mode.hwdge,
            name=f"{dma_name_prefix}_q_head_{head_idx}",
        )
        q_head_transposed_psum = nl.ndarray(
            (HEAD_DIM, row_count), dtype=nl.bfloat16, buffer=nl.psum
        )
        nisa.nc_transpose(dst=q_head_transposed_psum, data=q_head)
        nisa.tensor_copy(
            dst=q_transposed[
                0:HEAD_DIM, head_idx, output_row_start : output_row_start + row_count
            ],
            src=q_head_transposed_psum,
        )


def _load_query_metadata_group(
    dst: nl.NkiTensor,
    src: nl.NkiTensor,
    query_row_offset,
    input_row_start: int,
    output_row_start: int,
    row_count: int,
    row_width: int,
    dma_name: str,
) -> None:
    """Load one aligned group of query metadata from dynamic HBM rows."""
    if row_count == 0:
        return
    source_view = src.ap(
        pattern=[[row_width, row_count], [1, row_width]],
        offset=input_row_start * row_width,
        scalar_offset=query_row_offset,
        indirect_dim=0,
    )
    nisa.dma_copy(
        dst=dst[output_row_start : output_row_start + row_count, 0:row_width],
        src=source_view,
        dge_mode=nisa.dge_mode.hwdge,
        name=dma_name,
    )


def _row_state(
    query_positions_i32: nl.NkiTensor,
    query_valid_i32: nl.NkiTensor,
    query_lower_i32: nl.NkiTensor,
    valid_context_size_i32: nl.NkiTensor,
    rows: int,
) -> nl.NkiTensor:
    """Return FP32 [rows, 3]: the key bounds of each row and its canonical-output flag.

    Column 0 is the largest eligible key position: ``min(qpos, Kvalid - 1)``
    for a valid row and ``-1`` for an invalid or padding row. Positions are
    below 2^24, so FP32 is exact. Column 1 is 1.0 if the row takes the
    canonical ``lower + 0..2047`` result (``qpos - lower < 2048`` or an
    invalid row), else 0.0. Column 2 is the smallest eligible key position
    ``lower``.

    The flag and the lower bound share a tensor with the bound on purpose. Every pass-1 tile reads
    the bound, so the backend allocator keeps this tensor in SBUF. A separate
    small tensor that only the output reads lives across all the scan loops
    without a use. The allocator can then drop it and put its reload in a loop
    body that runs zero times. The output would then read stale data.
    """
    valid_context_rows_i32 = nl.ndarray((rows, 1), dtype=nl.int32, buffer=nl.sbuf)
    stream_shuffle_broadcast(src=valid_context_size_i32, dst=valid_context_rows_i32)
    last_valid_i32 = nl.ndarray((rows, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=last_valid_i32, data=valid_context_rows_i32, op0=nl.add, operand0=-1
    )
    bound_i32 = nl.ndarray((rows, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=bound_i32, data1=query_positions_i32, data2=last_valid_i32, op=nl.minimum
    )
    # bound = (bound + 1) * valid - 1 maps an invalid row to -1.
    nisa.tensor_scalar(dst=bound_i32, data=bound_i32, op0=nl.add, operand0=1)
    nisa.tensor_tensor(
        dst=bound_i32, data1=bound_i32, data2=query_valid_i32, op=nl.multiply
    )
    nisa.tensor_scalar(dst=bound_i32, data=bound_i32, op0=nl.add, operand0=-1)
    row_state = nl.ndarray((rows, 3), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=row_state[0:rows, 0:1], src=bound_i32)
    nisa.tensor_copy(dst=row_state[0:rows, 2:3], src=query_lower_i32)
    local_position_i32 = nl.ndarray((rows, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=local_position_i32,
        data1=query_positions_i32,
        data2=query_lower_i32,
        op=nl.subtract,
    )
    early_f32 = nl.ndarray((rows, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=early_f32, data=local_position_i32, op0=nl.less, operand0=TOP_K
    )
    invalid_f32 = nl.ndarray((rows, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=invalid_f32, data=query_valid_i32, op0=nl.equal, operand0=0)
    nisa.tensor_tensor(
        dst=row_state[0:rows, 1:2], data1=early_f32, data2=invalid_f32, op=nl.maximum
    )
    return row_state


# =============================================================================
# Pass 1
# =============================================================================


class _TileCursor:
    """Runtime tile addresses of one program, newest tile first.

    Iteration ``m`` of program ``p`` handles tile ``T - p - 2m``, where ``T``
    is the tile of the newest selectable key. A tile index below zero is a
    virtual tile: its HBM row offset is clamped to zero and the mask removes
    all of its keys.
    """

    def __init__(
        self,
        rows: int,
        program_id: int,
        top_tile_i32: nl.NkiTensor,
        lower_f32: nl.NkiTensor,
    ):
        self.rows = rows
        # The smallest eligible key of each row, FP32 [rows, 1].
        self.lower_f32 = lower_f32
        # Branch on the program, so that the tile offset is a static integer.
        first_tile_offset = 0 if program_id == 0 else -1
        # The first tile start of this program as INT32 [1, 1] and FP32 [rows, 1].
        self.first_start_i32 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=self.first_start_i32,
            data=top_tile_i32,
            op0=nl.add,
            operand0=first_tile_offset,
            op1=nl.multiply,
            operand1=KEY_TILE_SIZE,
        )
        self.start_i32 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        self.start_rows_i32 = nl.ndarray((rows, 1), dtype=nl.int32, buffer=nl.sbuf)
        self.start_f32 = nl.ndarray((rows, 1), dtype=nl.float32, buffer=nl.sbuf)
        self.key_row_i32 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        self.slot_row_i32 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        self.mask_low_f32 = nl.ndarray((rows, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=self.start_i32, src=self.first_start_i32)
        stream_shuffle_broadcast(src=self.start_i32, dst=self.start_rows_i32)
        nisa.tensor_copy(dst=self.start_f32, src=self.start_rows_i32)
        nisa.memset(dst=self.slot_row_i32, value=0)
        self._derive()

    def advance(self) -> None:
        """Move to the next older tile of this program."""
        nisa.tensor_scalar(
            dst=self.start_i32,
            data=self.start_i32,
            op0=nl.add,
            operand0=-LNC_CONTEXT_STRIDE,
        )
        nisa.tensor_scalar(
            dst=self.start_f32,
            data=self.start_f32,
            op0=nl.add,
            operand0=-float(LNC_CONTEXT_STRIDE),
        )
        nisa.tensor_scalar(
            dst=self.slot_row_i32, data=self.slot_row_i32, op0=nl.add, operand0=P_MAX
        )
        self._derive()

    def _derive(self) -> None:
        nisa.tensor_scalar(
            dst=self.key_row_i32, data=self.start_i32, op0=nl.maximum, operand0=0
        )
        # A key j of the tile is eligible only if start + j >= lower >= 0.
        nisa.tensor_tensor(
            dst=self.mask_low_f32,
            data1=self.lower_f32,
            data2=self.start_f32,
            op=nl.subtract,
        )
        nisa.tensor_scalar(
            dst=self.mask_low_f32, data=self.mask_low_f32, op0=nl.maximum, operand0=0.0
        )


class _BookkeepingSet:
    """SBUF scalars and registers of the next-key-row DMA and the scratch store of one tile position.

    The scalars are columns of tensors that ``_bookkeeping_sets`` allocates
    once for all positions. Separate ``[1, 1]`` tensors are not enough: the
    allocator gives two tensors with consecutive live ranges the same address,
    and then the second tile waits for the DMAs of the first tile.
    """

    def __init__(self, tensors: dict, position: int):
        c = position * SCALAR_SPACING
        self.next_key_row_i32 = tensors["next_key_row"][0:1, c : c + 1]
        self.store_offset_i32 = tensors["store_offset"][0:1, c : c + 1]
        self.store_low_i32 = tensors["store_low"][0:1, c : c + 1]
        self.key_row_register = nisa.register_alloc()
        self.store_register = nisa.register_alloc()


def _bookkeeping_sets(positions: int) -> list:
    """One ``_BookkeepingSet`` for each tile position, with different SBUF addresses."""
    tensors = {
        name: nl.ndarray(
            (1, positions * SCALAR_SPACING), dtype=nl.int32, buffer=nl.sbuf
        )
        for name in ("next_key_row", "store_offset", "store_low")
    }
    return [_BookkeepingSet(tensors, position) for position in range(positions)]


def _load_keys(
    k: nl.NkiTensor,
    key_transposed: nl.NkiTensor,
    key_row_register,
    dma_name_prefix: str,
) -> None:
    """Load 4096 FP8 keys from row ``key_row_register``, transpose them and convert them to BF16.

    One DMA moves ``DYNAMIC_KEY_DMA_KEYS`` keys. All DMAs share the one row
    register. The scalar-engine copy from PSUM converts the FP8 keys to BF16.
    This conversion is exact.
    """
    chunks_per_dma = DYNAMIC_KEY_DMA_KEYS // KEY_CHUNK_SIZE
    key_dtype = k.dtype
    for dma_idx in range(KEY_TILE_SIZE // DYNAMIC_KEY_DMA_KEYS):
        key_group = nl.ndarray(
            (KEY_CHUNK_SIZE, chunks_per_dma, HEAD_DIM), dtype=key_dtype, buffer=nl.sbuf
        )
        group_row = dma_idx * DYNAMIC_KEY_DMA_KEYS
        # Partition p, chunk c holds key row group_row + 128 c + p.
        key_hbm_view = k.ap(
            pattern=[
                [HEAD_DIM, KEY_CHUNK_SIZE],
                [KEY_CHUNK_SIZE * HEAD_DIM, chunks_per_dma],
                [1, HEAD_DIM],
            ],
            offset=group_row * HEAD_DIM,
            scalar_offset=key_row_register,
            indirect_dim=0,
        )
        nisa.dma_copy(
            dst=key_group,
            src=key_hbm_view,
            dge_mode=nisa.dge_mode.hwdge,
            name=f"{dma_name_prefix}_group_{dma_idx}",
        )
        for sub_idx in range(chunks_per_dma):
            chunk_idx = dma_idx * chunks_per_dma + sub_idx
            column = chunk_idx * KEY_CHUNK_SIZE
            if key_dtype == nl.bfloat16:
                chunk_psum = nl.ndarray((HEAD_DIM, KEY_CHUNK_SIZE), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=chunk_psum, data=key_group[0:KEY_CHUNK_SIZE, sub_idx, 0:HEAD_DIM])
                nisa.tensor_copy(
                    dst=key_transposed[0:HEAD_DIM, column : column + KEY_CHUNK_SIZE],
                    src=chunk_psum,
                    engine=nisa.scalar_engine,
                )
                continue
            # An FP8 transpose writes every second byte of PSUM (output
            # element step 2), so the PSUM tile has 2 x 128 FP8 slots.
            chunk_psum = nl.ndarray(
                (HEAD_DIM, 2 * KEY_CHUNK_SIZE), dtype=key_dtype, buffer=nl.psum
            )
            chunk_view = chunk_psum.ap(
                pattern=[[chunk_psum.strides[0], HEAD_DIM], [2, KEY_CHUNK_SIZE]],
                offset=0,
            )
            nisa.nc_transpose(
                dst=chunk_view, data=key_group[0:KEY_CHUNK_SIZE, sub_idx, 0:HEAD_DIM]
            )
            nisa.tensor_copy(
                dst=key_transposed[0:HEAD_DIM, column : column + KEY_CHUNK_SIZE],
                src=chunk_view,
                engine=nisa.scalar_engine,
            )


def _score_keys(
    key_transposed: nl.NkiTensor,
    q_transposed: nl.NkiTensor,
    weights_sbuf: nl.NkiTensor,
    scores: nl.NkiTensor,
    rows: int,
) -> None:
    """Score one key tile into ``scores`` (FP32 ``[rows, 4096]``), head by head.

    The order of the (group, head) pairs is ``(0, h), (1, h), (0, h + 1), ...``.
    One pair is four matmuls into one FP32 PSUM group, one relu with the scale
    on the scalar engine and one multiply-add on the vector engine. Thus two
    consecutive multiply-adds write different accumulators. Each element gets
    the multiply-adds of the heads in head order.
    """
    groups = KEY_TILE_SIZE // SCORE_GROUP_SIZE
    head_relu_buffers = [
        nl.ndarray((rows, SCORE_GROUP_SIZE), dtype=nl.float32, buffer=nl.sbuf)
        for _ in range(SCORE_RELU_BUFFERS)
    ]
    for head_idx in range(NUM_HEADS):
        for group_idx in range(groups):
            group_start = group_idx * SCORE_GROUP_SIZE
            accumulator = scores[0:rows, group_start : group_start + SCORE_GROUP_SIZE]
            head_psum = nl.ndarray(
                (rows, SCORE_GROUP_SIZE), dtype=nl.float32, buffer=nl.psum
            )
            for matmul_idx in range(SCORE_GROUP_SIZE // MATMUL_TILE_SIZE):
                psum_start = matmul_idx * MATMUL_TILE_SIZE
                key_start = group_start + psum_start
                nisa.nc_matmul(
                    dst=head_psum[0:rows, psum_start : psum_start + MATMUL_TILE_SIZE],
                    stationary=q_transposed[0:HEAD_DIM, head_idx, 0:rows],
                    moving=key_transposed[
                        0:HEAD_DIM, key_start : key_start + MATMUL_TILE_SIZE
                    ],
                )
            head_relu = head_relu_buffers[
                (head_idx * groups + group_idx) % SCORE_RELU_BUFFERS
            ]
            nisa.activation(
                dst=head_relu, op=nl.relu, data=head_psum, scale=INV_SQRT_HEAD_DIM
            )
            if head_idx == 0:
                nisa.tensor_scalar(
                    dst=accumulator,
                    data=head_relu,
                    op0=nl.multiply,
                    operand0=weights_sbuf[0:rows, 0:1],
                    engine=nisa.vector_engine,
                )
            else:
                nisa.scalar_tensor_tensor(
                    dst=accumulator,
                    data=head_relu,
                    op0=nl.multiply,
                    operand0=weights_sbuf[0:rows, head_idx : head_idx + 1],
                    op1=nl.add,
                    operand1=accumulator,
                )


def _mask_to_bf16(
    scores: nl.NkiTensor,
    store_buffer: nl.NkiTensor,
    bound_f32: nl.NkiTensor,
    cursor: _TileCursor,
    rows: int,
) -> None:
    """Write the masked tile as BF16. An ineligible key becomes ``-inf``.

    ``range_select`` needs ``FP32_MIN`` as the fill value. The BF16 output
    rounds it to ``-inf``. On device, a top-k call with ``n = 32768`` and
    32640 equal ``-inf`` values is correct and raises no GpSimd exception.
    """
    relative_bound = nl.ndarray((rows, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=relative_bound, data1=bound_f32, data2=cursor.start_f32, op=nl.subtract
    )
    nisa.range_select(
        dst=store_buffer,
        on_true_tile=scores,
        comp_op0=nl.greater_equal,
        comp_op1=nl.less_equal,
        bound0=cursor.mask_low_f32,
        bound1=relative_bound,
        reduce_cmd=nisa.reduce_cmd.reset_reduce,
        reduce_res=None,
        reduce_op=nl.maximum,
        range_start=0,
        on_false_value=FP32_MIN,
    )


def _pass1(
    k: nl.NkiTensor,
    q_transposed: nl.NkiTensor,
    weights_sbuf: nl.NkiTensor,
    bound_f32: nl.NkiTensor,
    lower_f32: nl.NkiTensor,
    rows: int,
    program_id: int,
    scratch: nl.NkiTensor,
    name: str,
) -> dict:
    """Score, mask and store every key tile of this program to the HBM scratch.

    Each tile scores its keys, sets the row of the next key tile in its own
    scalar and register, starts the key load of the next tile, masks the
    scores to BF16, stores them to the scratch and moves the cursor. The main
    loop has ``BODY_TILES`` tiles in each iteration (``[0, 4 (n // 4))``). A
    pair loop and a single-tile loop (each at most one iteration) process the
    rest. The tiles after the last tile of the last segment get ``NEG_FILL``.

    Returns:
        ``dict(tile_count_i32, segment_count_i32, cursor, rows)`` for the selection.
    """
    key_storage = k.shape[0]
    top_key_f32 = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_partition_reduce(dst=top_key_f32, op=nl.maximum, data=bound_f32)
    nisa.tensor_scalar(
        dst=top_key_f32,
        data=top_key_f32,
        op0=nl.maximum,
        operand0=0.0,
        op1=nl.minimum,
        operand1=float(key_storage - 1),
    )
    top_key_i32 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=top_key_i32, src=top_key_f32)
    top_tile_i32 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=top_tile_i32, data=top_key_i32, op0=nl.right_shift, operand0=KEY_TILE_SHIFT
    )
    tile_count_i32 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=tile_count_i32, data=top_tile_i32, op0=nl.right_shift, operand0=1
    )
    nisa.tensor_scalar(dst=tile_count_i32, data=tile_count_i32, op0=nl.add, operand0=1)
    segment_count_i32 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=segment_count_i32,
        data=tile_count_i32,
        op0=nl.add,
        operand0=SEGMENT_TILES - 1,
    )
    nisa.tensor_scalar(
        dst=segment_count_i32,
        data=segment_count_i32,
        op0=nl.right_shift,
        operand0=SEGMENT_TILES.bit_length() - 1,
    )
    cursor = _TileCursor(
        rows=rows, program_id=program_id, top_tile_i32=top_tile_i32, lower_f32=lower_f32
    )

    scores = nl.ndarray((rows, KEY_TILE_SIZE), dtype=nl.float32, buffer=nl.sbuf)
    store_buffer = nl.ndarray((rows, KEY_TILE_SIZE), dtype=nl.bfloat16, buffer=nl.sbuf)
    key_transposed = nl.ndarray(
        (HEAD_DIM, KEY_TILE_SIZE), dtype=nl.bfloat16, buffer=nl.sbuf
    )
    sets = _bookkeeping_sets(BODY_TILES)
    store_tile_i32 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=store_tile_i32, value=0)

    def _store(book: _BookkeepingSet, name_suffix: str):
        # Element offset of tile m: (m // 8) * 128 * 32768 + (m % 8) * 4096.
        nisa.tensor_scalar(
            dst=book.store_offset_i32,
            data=store_tile_i32,
            op0=nl.right_shift,
            operand0=3,
        )
        nisa.tensor_scalar(
            dst=book.store_offset_i32,
            data=book.store_offset_i32,
            op0=nl.multiply,
            operand0=P_MAX * SEGMENT_KEYS,
        )
        nisa.tensor_scalar(
            dst=book.store_low_i32,
            data=store_tile_i32,
            op0=nl.bitwise_and,
            operand0=SEGMENT_TILES - 1,
        )
        nisa.scalar_tensor_tensor(
            dst=book.store_offset_i32,
            data=book.store_low_i32,
            op0=nl.multiply,
            operand0=KEY_TILE_SIZE,
            op1=nl.add,
            operand1=book.store_offset_i32,
        )
        nisa.register_load(dst=book.store_register, src=book.store_offset_i32)
        nisa.dma_copy(
            dst=scratch.ap(
                pattern=[[SEGMENT_KEYS, rows], [1, KEY_TILE_SIZE]],
                offset=0,
                scalar_offset=book.store_register,
                indirect_dim=1,
            ),
            src=store_buffer,
            dge_mode=nisa.dge_mode.hwdge,
            engine=SCRATCH_DMA_ENGINE,
            name=f"{name}_store{name_suffix}",
        )
        nisa.tensor_scalar(
            dst=store_tile_i32, data=store_tile_i32, op0=nl.add, operand0=1
        )

    def _tile(position: int, suffix: str):
        book = sets[position]
        _score_keys(
            key_transposed=key_transposed,
            q_transposed=q_transposed,
            weights_sbuf=weights_sbuf,
            scores=scores,
            rows=rows,
        )
        nisa.tensor_scalar(
            dst=book.next_key_row_i32,
            data=cursor.start_i32,
            op0=nl.add,
            operand0=-LNC_CONTEXT_STRIDE,
            op1=nl.maximum,
            operand1=0,
        )
        nisa.register_load(dst=book.key_row_register, src=book.next_key_row_i32)
        _load_keys(
            k=k,
            key_transposed=key_transposed,
            key_row_register=book.key_row_register,
            dma_name_prefix=f"{name}_next{suffix}",
        )
        _mask_to_bf16(
            scores=scores,
            store_buffer=store_buffer,
            bound_f32=bound_f32,
            cursor=cursor,
            rows=rows,
        )
        _store(book, suffix)
        cursor.advance()

    first = sets[0]
    nisa.register_load(dst=first.key_row_register, src=cursor.key_row_i32)
    _load_keys(
        k=k,
        key_transposed=key_transposed,
        key_row_register=first.key_row_register,
        dma_name_prefix=f"{name}_first",
    )

    # Loop sizes 4, 2, 1. Loop s covers [e_2s, e_s), where e_s = s (n >> log2 s)
    # and e_1 = n. The loops of size 2 and 1 run at most one iteration.
    sizes = [BODY_TILES >> shift for shift in range(BODY_TILES.bit_length())]
    tile_register = nisa.register_alloc()
    end_register = nisa.register_alloc()
    end_i32 = {
        size: nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf) for size in sizes[:-1]
    }
    for size in sizes[:-1]:
        nisa.tensor_scalar(
            dst=end_i32[size],
            data=tile_count_i32,
            op0=nl.right_shift,
            operand0=size.bit_length() - 1,
        )
        nisa.tensor_scalar(
            dst=end_i32[size], data=end_i32[size], op0=nl.multiply, operand0=size
        )
    registers = {}
    for size in sizes[:-2]:
        registers[size] = nisa.register_alloc()
        nisa.register_load(dst=registers[size], src=end_i32[size])
    registers[2] = tile_register
    nisa.register_load(dst=tile_register, src=end_i32[2])
    registers[1] = end_register
    nisa.register_load(dst=end_register, src=tile_count_i32)

    def _body(size: int):
        suffixes = LOOP_SUFFIXES[size]

        def body(_):
            for position, suffix in enumerate(suffixes):
                _tile(position, suffix)

        return body

    start = 0
    for size in sizes:
        nl.fori_loop(start, registers[size], _body(size), step=size)
        start = registers[size]

    # Tail tiles of the last segment: NEG_FILL.
    fill_end_i32 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=fill_end_i32,
        data=segment_count_i32,
        op0=nl.multiply,
        operand0=SEGMENT_TILES,
    )
    nisa.memset(dst=store_buffer, value=NEG_FILL)
    fill_start_register = nisa.register_alloc()
    fill_end_register = nisa.register_alloc()
    nisa.register_load(dst=fill_start_register, src=tile_count_i32)
    nisa.register_load(dst=fill_end_register, src=fill_end_i32)

    def _fill(_):
        _store(first, "_fill")

    nl.fori_loop(fill_start_register, fill_end_register, _fill, step=1)
    return dict(
        tile_count_i32=tile_count_i32,
        segment_count_i32=segment_count_i32,
        cursor=cursor,
        rows=rows,
    )


# =============================================================================
# Selection
# =============================================================================


def _select(
    tiles: dict,
    scratch: nl.NkiTensor,
    cand_values_hbm: nl.NkiTensor,
    cand_positions_hbm: nl.NkiTensor,
    program_id: int,
    consts: dict,
    name: str,
) -> nl.NkiTensor:
    """Stage 1, program merge, exchange and final merge. Returns INT32 [64, 2048] owned rows."""
    cand_columns = cand_values_hbm.shape[1]
    segment_register = nisa.register_alloc()
    nisa.register_load(dst=segment_register, src=tiles["segment_count_i32"])

    # Segment base position (FP32 per row): first tile start - 65536 s.
    base_f32 = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    base_rows_i32 = nl.ndarray((P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    stream_shuffle_broadcast(src=tiles["cursor"].first_start_i32, dst=base_rows_i32)
    nisa.tensor_copy(dst=base_f32, src=base_rows_i32)
    segment_offset_i32 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=segment_offset_i32, value=0)
    result_offset_i32 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=result_offset_i32, value=0)
    segment_offset_register = nisa.register_alloc()
    result_offset_register = nisa.register_alloc()

    snakes = [
        nl.ndarray((P_MAX, CHUNK_KEYS), dtype=nl.bfloat16, buffer=nl.sbuf)
        for _ in range(2)
    ]
    stage_values = [
        nl.ndarray((P_MAX, TOP_K), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(2)
    ]
    stage_slots = [
        nl.ndarray((P_MAX, TOP_K), dtype=nl.uint32, buffer=nl.sbuf) for _ in range(2)
    ]
    stage_positions = [
        nl.ndarray((P_MAX, RESULT_COLUMNS), dtype=nl.float32, buffer=nl.sbuf)
        for _ in range(2)
    ]
    decode = [
        nl.ndarray((P_MAX, RESULT_COLUMNS), dtype=nl.uint32, buffer=nl.sbuf)
        for _ in range(2)
    ]

    # ---- Stage 1: one top-k per (row group, segment). ----
    def _segment(_):
        nisa.register_load(dst=segment_offset_register, src=segment_offset_i32)
        nisa.register_load(dst=result_offset_register, src=result_offset_i32)
        for group in range(ROW_GROUPS):
            buf = group % 2
            # Partition 16 g' + c of the snake holds row 8 group + g',
            # keys [2048 c, 2048 c + 2048) of segment s.
            nisa.dma_copy(
                dst=snakes[buf],
                src=scratch.ap(
                    pattern=[
                        [SEGMENT_KEYS, GROUP_ROWS],
                        [CHUNK_KEYS, SNAKE],
                        [1, CHUNK_KEYS],
                    ],
                    offset=group * GROUP_ROWS * SEGMENT_KEYS,
                    scalar_offset=segment_offset_register,
                    indirect_dim=1,
                ),
                dge_mode=nisa.dge_mode.hwdge,
                engine=SCRATCH_DMA_ENGINE,
                name=f"{name}_snake_{group}",
            )
            nisa.topk(
                val_dst=stage_values[buf],
                idx_dst=stage_slots[buf],
                src=snakes[buf],
                n=SEGMENT_KEYS,
            )
            _decode_positions(
                slots=stage_slots[buf][0:P_MAX, 0:RESULT_COLUMNS],
                base_f32=base_f32,
                positions=stage_positions[buf],
                tmp=decode,
            )
            row0 = group * P_MAX
            nisa.dma_copy(
                dst=cand_values_hbm.ap(
                    pattern=[[cand_columns, P_MAX], [1, RESULT_COLUMNS]],
                    offset=row0 * cand_columns,
                    scalar_offset=result_offset_register,
                    indirect_dim=1,
                ),
                src=stage_values[buf][0:P_MAX, 0:RESULT_COLUMNS],
                dge_mode=nisa.dge_mode.hwdge,
                name=f"{name}_cand_values_{group}",
            )
            nisa.dma_copy(
                dst=cand_positions_hbm.ap(
                    pattern=[[cand_columns, P_MAX], [1, RESULT_COLUMNS]],
                    offset=row0 * cand_columns,
                    scalar_offset=result_offset_register,
                    indirect_dim=1,
                ),
                src=stage_positions[buf],
                dge_mode=nisa.dge_mode.hwdge,
                name=f"{name}_cand_positions_{group}",
            )
        nisa.tensor_scalar(
            dst=segment_offset_i32,
            data=segment_offset_i32,
            op0=nl.add,
            operand0=P_MAX * SEGMENT_KEYS,
        )
        nisa.tensor_scalar(
            dst=result_offset_i32,
            data=result_offset_i32,
            op0=nl.add,
            operand0=RESULT_COLUMNS,
        )
        nisa.tensor_scalar(
            dst=base_f32,
            data=base_f32,
            op0=nl.add,
            operand0=-float(SEGMENT_TILES * LNC_CONTEXT_STRIDE),
        )

    nl.fori_loop(0, segment_register, _segment, step=1)

    # Columns of the candidate blocks after the last segment are empty.
    used_columns_i32 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=used_columns_i32,
        data=tiles["segment_count_i32"],
        op0=nl.multiply,
        operand0=RESULT_COLUMNS,
    )
    used_rows_i32 = nl.ndarray((P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    stream_shuffle_broadcast(src=used_columns_i32, dst=used_rows_i32)
    used_f32 = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=used_f32, src=used_rows_i32)
    column_iota = nl.ndarray((P_MAX, cand_columns), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(
        dst=column_iota, pattern=[[1, cand_columns]], offset=0, channel_multiplier=0
    )
    empty_u8 = nl.ndarray((P_MAX, cand_columns), dtype=nl.uint8, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=empty_u8, data=column_iota, op0=nl.greater_equal, operand0=used_f32
    )
    fill_bf = nl.ndarray((P_MAX, cand_columns), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=fill_bf, value=NEG_FILL)
    zero_f32 = nl.ndarray((P_MAX, cand_columns), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=zero_f32, value=0.0)

    # ---- Program merge: one top-k per row group over 16 x 2048 slots. ----
    results_values = nl.ndarray(
        (P_MAX, ROW_GROUPS * RESULT_COLUMNS), dtype=nl.bfloat16, buffer=nl.sbuf
    )
    results_positions = nl.ndarray(
        (P_MAX, ROW_GROUPS * RESULT_COLUMNS), dtype=nl.float32, buffer=nl.sbuf
    )
    cand_v = [
        nl.ndarray((P_MAX, cand_columns), dtype=nl.bfloat16, buffer=nl.sbuf)
        for _ in range(2)
    ]
    cand_p = [
        nl.ndarray((P_MAX, cand_columns), dtype=nl.float32, buffer=nl.sbuf)
        for _ in range(2)
    ]
    merge_values = nl.ndarray((P_MAX, TOP_K), dtype=nl.bfloat16, buffer=nl.sbuf)
    merge_slots = nl.ndarray((P_MAX, TOP_K), dtype=nl.uint32, buffer=nl.sbuf)
    work = _LookupWork()
    for group in range(ROW_GROUPS):
        buf = group % 2
        row0 = group * P_MAX
        nisa.dma_copy(
            dst=cand_v[buf],
            src=cand_values_hbm[row0 : row0 + P_MAX, 0:cand_columns],
            dge_mode=nisa.dge_mode.hwdge,
            name=f"{name}_merge_values_{group}",
        )
        nisa.dma_copy(
            dst=cand_p[buf],
            src=cand_positions_hbm[row0 : row0 + P_MAX, 0:cand_columns],
            dge_mode=nisa.dge_mode.hwdge,
            name=f"{name}_merge_positions_{group}",
        )
        # An empty slot has NEG_FILL and position 0. Its HBM columns are not
        # written in this query tile. A NaN there would reach the lookup sum.
        nisa.tensor_copy_predicated(dst=cand_v[buf], src=fill_bf, predicate=empty_u8)
        nisa.tensor_copy_predicated(dst=cand_p[buf], src=zero_f32, predicate=empty_u8)
        nisa.topk(
            val_dst=merge_values, idx_dst=merge_slots, src=cand_v[buf], n=MERGE_SLOTS
        )
        column0 = group * RESULT_COLUMNS
        nisa.tensor_copy(
            dst=results_values[0:P_MAX, column0 : column0 + RESULT_COLUMNS],
            src=merge_values[0:P_MAX, 0:RESULT_COLUMNS],
            engine=nisa.scalar_engine,
        )
        _lookup_positions(
            slots=merge_slots[0:P_MAX, 0:RESULT_COLUMNS],
            cand_positions=cand_p[buf],
            consts=consts,
            work=work,
            snake_out=results_positions[0:P_MAX, column0 : column0 + RESULT_COLUMNS],
        )

    # ---- Exchange the results of the peer-owned row groups (8 .. 15). ----
    half = OWNED_GROUPS * RESULT_COLUMNS
    recv_values = nl.ndarray((P_MAX, half), dtype=nl.bfloat16, buffer=nl.sbuf)
    recv_positions = nl.ndarray((P_MAX, half), dtype=nl.float32, buffer=nl.sbuf)
    peer_program = 1 - program_id
    nisa.sendrecv(
        src=results_values[0:P_MAX, half : 2 * half],
        dst=recv_values,
        send_to_rank=peer_program,
        recv_from_rank=peer_program,
        pipe_id=CANDIDATE_PIPE_VALUES,
        dma_engine=nisa.dma_engine.dma,
        name=f"{name}_values_sendrecv",
    )
    nisa.sendrecv(
        src=results_positions[0:P_MAX, half : 2 * half],
        dst=recv_positions,
        send_to_rank=peer_program,
        recv_from_rank=peer_program,
        pipe_id=CANDIDATE_PIPE_POSITIONS,
        dma_engine=nisa.dma_engine.dma,
        name=f"{name}_positions_sendrecv",
    )

    # ---- Final merge of the owned row groups (0 .. 7). ----
    final_i32 = nl.ndarray(
        (P_MAX // LNC_PROGRAMS, TOP_K), dtype=nl.int32, buffer=nl.sbuf
    )
    pair_v = nl.ndarray((P_MAX, 2 * RESULT_COLUMNS), dtype=nl.bfloat16, buffer=nl.sbuf)
    pair_p = nl.ndarray((P_MAX, 2 * RESULT_COLUMNS), dtype=nl.float32, buffer=nl.sbuf)
    rows_i32 = nl.ndarray((GROUP_ROWS, TOP_K), dtype=nl.int32, buffer=nl.sbuf)
    for group in range(OWNED_GROUPS):
        column0 = group * RESULT_COLUMNS
        nisa.tensor_copy(
            dst=pair_v[0:P_MAX, 0:RESULT_COLUMNS],
            src=results_values[0:P_MAX, column0 : column0 + RESULT_COLUMNS],
            engine=nisa.vector_engine,
        )
        nisa.tensor_copy(
            dst=pair_v[0:P_MAX, RESULT_COLUMNS : 2 * RESULT_COLUMNS],
            src=recv_values[0:P_MAX, column0 : column0 + RESULT_COLUMNS],
            engine=nisa.vector_engine,
        )
        nisa.tensor_copy(
            dst=pair_p[0:P_MAX, 0:RESULT_COLUMNS],
            src=results_positions[0:P_MAX, column0 : column0 + RESULT_COLUMNS],
            engine=nisa.scalar_engine,
        )
        nisa.tensor_copy(
            dst=pair_p[0:P_MAX, RESULT_COLUMNS : 2 * RESULT_COLUMNS],
            src=recv_positions[0:P_MAX, column0 : column0 + RESULT_COLUMNS],
            engine=nisa.scalar_engine,
        )
        nisa.topk(val_dst=merge_values, idx_dst=merge_slots, src=pair_v, n=FINAL_SLOTS)
        _lookup_positions(
            slots=merge_slots[0:P_MAX, 0:RESULT_COLUMNS],
            cand_positions=pair_p,
            consts=consts,
            work=work,
            rows_out=rows_i32,
        )
        # Row g of the group is on partition g of rows_i32.
        nisa.dma_copy(
            dst=final_i32[group * GROUP_ROWS : (group + 1) * GROUP_ROWS, 0:TOP_K],
            src=rows_i32,
            dge_mode=nisa.dge_mode.hwdge,
            name=f"{name}_final_rows_{group}",
        )
    return final_i32


def _decode_positions(
    slots: nl.NkiTensor, base_f32: nl.NkiTensor, positions: nl.NkiTensor, tmp: list
) -> None:
    """Absolute positions of one stage-1 result.

    Snake index ``i``: chunk ``q = i % 16``, offset ``c = i // 16``. The
    program-local key is ``32768 s + 2048 q + c``. It is in program tile
    ``8 s + q // 2`` at column ``2048 (q % 2) + c``. Program tile ``m`` starts
    at ``first_start - 8192 m``. ``base_f32`` is ``first_start - 65536 s``.
    The bit operations run on UINT32, the sums on FP32 (exact below 2^24).
    """
    chunk_u, part_u = tmp
    nisa.tensor_scalar(dst=chunk_u, data=slots, op0=nl.bitwise_and, operand0=SNAKE - 1)
    nisa.tensor_scalar(dst=part_u, data=slots, op0=nl.right_shift, operand0=4)
    nisa.tensor_scalar(dst=positions, data=part_u, op0=nl.add, operand0=base_f32)
    # positions += 2048 (q & 1)
    nisa.tensor_scalar(dst=part_u, data=chunk_u, op0=nl.bitwise_and, operand0=1)
    nisa.scalar_tensor_tensor(
        dst=positions,
        data=part_u,
        op0=nl.multiply,
        operand0=float(CHUNK_KEYS),
        op1=nl.add,
        operand1=positions,
    )
    # positions -= 8192 (q >> 1)
    nisa.tensor_scalar(dst=part_u, data=chunk_u, op0=nl.right_shift, operand0=1)
    nisa.scalar_tensor_tensor(
        dst=positions,
        data=part_u,
        op0=nl.multiply,
        operand0=-float(LNC_CONTEXT_STRIDE),
        op1=nl.add,
        operand1=positions,
    )


class _LookupWork:
    """SBUF and PSUM buffers of ``_lookup_positions`` (one set, reused).

    Every matmul into the reused PSUM tiles sets ``accumulate=False``. The
    default (``None``) adds to the result of the previous lookup.
    """

    def __init__(self):
        self.col_f = nl.ndarray(
            (P_MAX, RESULT_COLUMNS), dtype=nl.float32, buffer=nl.sbuf
        )
        self.lane_bf = nl.ndarray(
            (P_MAX, RESULT_COLUMNS), dtype=nl.bfloat16, buffer=nl.sbuf
        )
        self.tmp_u = nl.ndarray(
            (P_MAX, RESULT_COLUMNS), dtype=nl.uint32, buffer=nl.sbuf
        )
        self.x_col = nl.ndarray((P_MAX, TOP_K), dtype=nl.float32, buffer=nl.sbuf)
        self.x_lane = nl.ndarray((P_MAX, TOP_K), dtype=nl.bfloat16, buffer=nl.sbuf)
        self.col_u = nl.ndarray((P_MAX, TOP_K), dtype=nl.uint32, buffer=nl.sbuf)
        self.gathered = nl.ndarray((P_MAX, TOP_K), dtype=nl.float32, buffer=nl.sbuf)
        self.rows_f = nl.ndarray((P_MAX, TOP_K), dtype=nl.float32, buffer=nl.sbuf)
        self.psum_a = nl.ndarray((P_MAX, TOP_K), dtype=nl.float32, buffer=nl.psum)
        self.psum_b = nl.ndarray((P_MAX, TOP_K), dtype=nl.float32, buffer=nl.psum)


def _lookup_positions(
    slots: nl.NkiTensor,
    cand_positions: nl.NkiTensor,
    consts: dict,
    work: _LookupWork,
    snake_out: nl.NkiTensor = None,
    rows_out: nl.NkiTensor = None,
) -> None:
    """Positions of the 2048 winners of one merge (8 rows).

    ``slots[16 g + q, c]`` is the slot ``e`` of winner ``w = 16 c + q``. Its
    position is ``cand_positions[16 g + e % 16, e // 16]``, on another
    partition. Steps:

    1. A PE sum over the 16 partitions of the row broadcasts ``e // 16`` and
       ``e % 16`` of every winner to all 16 partitions (FP32 PSUM, exact).
    2. ``nc_n_gather`` takes column ``e // 16`` on every partition.
    3. A multiply by ``(e % 16 == partition % 16)`` keeps one partition, and a
       PE sum writes the position to all 16 partitions of the row
       (``rows[16 g + p, w]``). Positions are below 2^24, so FP32 is exact.

    ``snake_out`` gets the positions in the snake layout of the winners.
    ``rows_out`` (INT32 ``[8, 2048]``) gets row ``g`` on partition ``g``.
    """
    lane16 = consts["lane16"]
    lane16_bf = consts["lane16_bf"]
    ones_blk = consts["ones_blk"]
    ones_blk_bf = consts["ones_blk_bf"]
    cols = RESULT_COLUMNS
    nisa.tensor_scalar(dst=work.tmp_u, data=slots, op0=nl.right_shift, operand0=4)
    nisa.tensor_copy(dst=work.col_f, src=work.tmp_u, engine=nisa.vector_engine)
    nisa.tensor_scalar(
        dst=work.tmp_u, data=slots, op0=nl.bitwise_and, operand0=SNAKE - 1
    )
    nisa.tensor_copy(dst=work.lane_bf, src=work.tmp_u, engine=nisa.vector_engine)
    # x[k, 16 c + q] = v[k, c] * (k % 16 == q).
    for src, mask, dst in (
        (work.col_f, lane16, work.x_col),
        (work.lane_bf, lane16_bf, work.x_lane),
    ):
        nisa.tensor_tensor(
            dst=dst.ap(
                pattern=[[dst.strides[0], P_MAX], [SNAKE, cols], [1, SNAKE]], offset=0
            ),
            data1=src.ap(
                pattern=[[src.strides[0], P_MAX], [1, cols], [0, SNAKE]], offset=0
            ),
            data2=mask.ap(
                pattern=[[mask.strides[0], P_MAX], [0, cols], [1, SNAKE]], offset=0
            ),
            op=nl.multiply,
        )
    for m in range(TOP_K // LOOKUP_WIDTH):
        cs = slice(m * LOOKUP_WIDTH, (m + 1) * LOOKUP_WIDTH)
        nisa.nc_matmul(
            dst=work.psum_a[0:P_MAX, cs],
            stationary=ones_blk,
            moving=work.x_col[0:P_MAX, cs],
            accumulate=False,
        )
        nisa.nc_matmul(
            dst=work.psum_b[0:P_MAX, cs],
            stationary=ones_blk_bf,
            moving=work.x_lane[0:P_MAX, cs],
            accumulate=False,
        )
    nisa.tensor_copy(dst=work.col_u, src=work.psum_a, engine=nisa.scalar_engine)
    nisa.nc_n_gather(dst=work.gathered, data=cand_positions, indices=work.col_u)
    # Keep partition e % 16 of each winner.
    nisa.scalar_tensor_tensor(
        dst=work.gathered,
        data=work.psum_b,
        op0=nl.equal,
        operand0=consts["part16"],
        op1=nl.multiply,
        operand1=work.gathered,
    )
    if rows_out is not None:
        # One partition per row: rows_out[g, w].
        for m in range(TOP_K // LOOKUP_WIDTH):
            cs = slice(m * LOOKUP_WIDTH, (m + 1) * LOOKUP_WIDTH)
            nisa.nc_matmul(
                dst=work.psum_a[0:GROUP_ROWS, cs],
                stationary=consts["sum_rows"],
                moving=work.gathered[0:P_MAX, cs],
                accumulate=False,
            )
        nisa.tensor_copy(
            dst=rows_out,
            src=work.psum_a[0:GROUP_ROWS, 0:TOP_K],
            engine=nisa.scalar_engine,
        )
    if snake_out is not None:
        # Every partition of the row: rows_f[16 g + p, w], then the snake layout.
        for m in range(TOP_K // LOOKUP_WIDTH):
            cs = slice(m * LOOKUP_WIDTH, (m + 1) * LOOKUP_WIDTH)
            nisa.nc_matmul(
                dst=work.psum_a[0:P_MAX, cs],
                stationary=ones_blk,
                moving=work.gathered[0:P_MAX, cs],
                accumulate=False,
            )
        nisa.tensor_copy(dst=work.rows_f, src=work.psum_a, engine=nisa.scalar_engine)
        nisa.nc_n_gather(dst=snake_out, data=work.rows_f, indices=consts["snake_index"])


# =============================================================================
# Output
# =============================================================================


def _write_owned_rows(
    final_i32: nl.NkiTensor,
    row_state: nl.NkiTensor,
    output: nl.NkiTensor,
    query_row_offset,
    program_id: int,
    name: str,
) -> None:
    """Apply the canonical rows and write the owned rows of this program."""
    owned = P_MAX // LNC_PROGRAMS
    output_row_start = 0 if program_id == 0 else owned
    canonical = nl.ndarray((owned, TOP_K), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=canonical, pattern=[[1, TOP_K]], offset=0, channel_multiplier=0)
    # The canonical result of a row starts at its first eligible key. A
    # per-partition operand must be FP32, and positions below 2^24 are exact in it.
    nisa.tensor_scalar(
        dst=canonical, data=canonical, op0=nl.add, operand0=row_state[0:owned, 2:3]
    )
    use_canonical = nl.ndarray((owned, 1), dtype=nl.uint8, buffer=nl.sbuf)
    nisa.tensor_copy(dst=use_canonical, src=row_state[0:owned, 1:2])
    nisa.tensor_copy_predicated(
        dst=final_i32, src=canonical, predicate=use_canonical.broadcast(1, TOP_K)
    )
    nisa.dma_copy(
        dst=output.ap(
            pattern=[[TOP_K, owned], [1, TOP_K]],
            offset=output_row_start * TOP_K,
            scalar_offset=query_row_offset,
            indirect_dim=0,
        ),
        src=final_i32,
        dge_mode=nisa.dge_mode.hwdge,
        name=f"{name}_output",
    )


# =============================================================================
# Framework wrapper
# =============================================================================

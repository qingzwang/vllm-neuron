# SPDX-License-Identifier: Apache-2.0
"""Which tokens each of a chip's routed experts gets: the input of the prefill's expert loop (moe_fp4.moe_fp4_kernel)."""

import nki
import nki.isa as nisa
import nki.language as nl

from deepseek_v41_neuron.pf.kernels.lnc import sync_inputs

P = 128
CORES = 8  # GpSimd cores: nonzero_with_count works on the first of the 16 partitions of each
STRIDE = P // CORES
BLOCKS_A_TRIP = 4  # power of two: blocks that the experts' loop runs together


def _tile(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def blocks_of(tokens: int, top_k: int, experts: int, B: int) -> int:
    """The most blocks of ``B`` tokens that ``tokens`` tokens with ``top_k`` experts each can fill."""
    return (tokens * top_k + B - 1) // B + experts


@nki.jit
def dispatch_kernel(weights, choice, first, experts: int, B: int):
    """weights fp32 [T, K]: the routing weights of a token's experts (0: not routed), choice int32 [T, K]: their ids,
    first int32 [1, 1]: this chip's first expert, whose ``experts`` follow each other.

    Returns affinities bf16 [T * experts, 1]; tokens int32 [experts * T + B]: every expert's tokens in order, then -1, and
    B entries of -1; block_expert, block_start int32 [N, 1]: the expert of block b and the row of tokens.reshape(-1, B)
    that holds its tokens (block ``total``: the empty last row); trips int32 [1, 1]: groups of blocks to run."""
    T, K = weights.shape
    me = nl.program_id(0)
    N = blocks_of(T, K, experts, B)
    if T % P or experts % CORES or T % B or B & (B - 1):
        raise ValueError(f"unsupported dispatch: {T} tokens, {experts} experts, blocks of {B}")
    sync_inputs(weights, choice, first)
    shared = lambda shape, dtype, name: nl.ndarray(shape, dtype=dtype, buffer=nl.shared_hbm, name=name)  # noqa: E731
    affinities = shared((T * experts, 1), nl.bfloat16, "dispatch_affinities")
    tokens = shared((experts * T + B, 1), nl.int32, "dispatch_tokens")
    block_expert, block_start = shared((N, 1), nl.int32, "dispatch_expert"), shared((N, 1), nl.int32, "dispatch_start")
    trips, counts = shared((1, 1), nl.int32, "dispatch_trips"), shared((experts, 1), nl.int32, "dispatch_counts")
    hw = dict(dge_mode=nisa.dge_mode.hwdge)

    first_i, first_f = _tile((P, 1), nl.int32), _tile((P, 1))
    nisa.dma_copy(dst=first_i, src=first.ap(pattern=[[0, P], [1, 1]], offset=0))
    nisa.tensor_copy(dst=first_f, src=first_i)
    routed, found = _tile((P, T)), _tile((P, T + 1), nl.int32)
    spread = _tile((P, P), nl.bfloat16)
    nisa.memset(dst=spread, value=0.0)
    for g in range(me, experts // CORES, 2):  # eight experts at a time
        ids = _tile((P, CORES))
        nisa.iota(dst=ids, pattern=[[1, CORES]], offset=g * CORES, channel_multiplier=0)
        nisa.tensor_scalar(dst=ids, data=ids, op0=nl.add, operand0=first_f)
        for i in range(T // P):
            w, c_i, c = _tile((P, K)), _tile((P, K), nl.int32), _tile((P, K))
            nisa.dma_copy(dst=w, src=weights[i * P : (i + 1) * P, 0:K], **hw)
            nisa.dma_copy(dst=c_i, src=choice[i * P : (i + 1) * P, 0:K], **hw)
            nisa.tensor_copy(dst=c, src=c_i)
            total = _tile((P, CORES))
            for k in range(K):
                hit = _tile((P, CORES))
                nisa.tensor_scalar(dst=hit, data=ids, op0=nl.equal, operand0=c[0:P, k : k + 1])
                if k == 0:
                    nisa.tensor_scalar(dst=total, data=hit, op0=nl.multiply, operand0=w[0:P, 0:1])
                else:
                    nisa.scalar_tensor_tensor(dst=total, data=hit, op0=nl.multiply, operand0=w[0:P, k : k + 1], op1=nl.add,
                                              operand1=total)
            narrow = _tile((P, CORES), nl.bfloat16)
            nisa.tensor_copy(dst=narrow, src=total)
            nisa.dma_copy(dst=affinities.ap(pattern=[[experts, P], [1, CORES]], offset=i * P * experts + g * CORES), src=narrow,
                          **hw)
            # expert g * CORES + j of these tokens -> partition STRIDE * j of ``routed``
            nisa.tensor_copy(dst=spread[0:P, 0:P:STRIDE], src=narrow)
            turned = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=turned, data=spread)
            nisa.tensor_copy(dst=routed[0:P, i * P : (i + 1) * P], src=turned)
        nisa.nonzero_with_count(dst=found, src=routed, index_offset=0, padding_val=-1)
        for j in range(CORES):
            e, at = g * CORES + j, slice(j * STRIDE, j * STRIDE + 1)
            nisa.dma_copy(dst=tokens.ap(pattern=[[T, 1], [1, T]], offset=e * T), src=found[at, 0:T], **hw)
            nisa.dma_copy(dst=counts[e : e + 1, 0:1], src=found[at, T : T + 1], **hw)
    if me == 0:
        none = _tile((1, B), nl.int32)
        nisa.memset(dst=none, value=-1)
        nisa.dma_copy(dst=tokens.ap(pattern=[[B, 1], [1, B]], offset=experts * T), src=none, **hw)
    nisa.core_barrier(counts, (0, 1))

    # expert e's blocks end before block n[e]: the sum of the blocks of the experts up to e, on every partition
    n_i, n_f, upto, order = _tile((experts, 1), nl.int32), _tile((experts, 1)), _tile((experts, experts)), _tile((experts, 1))
    nisa.dma_copy(dst=n_i, src=counts)
    nisa.tensor_scalar(dst=n_i, data=n_i, op0=nl.add, operand0=B - 1)
    nisa.tensor_scalar(dst=n_i, data=n_i, op0=nl.right_shift, operand0=B.bit_length() - 1)
    nisa.tensor_copy(dst=n_f, src=n_i)
    nisa.iota(dst=upto, pattern=[[1, experts]], offset=0, channel_multiplier=0)
    nisa.iota(dst=order, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=upto, data=upto, op0=nl.greater_equal, operand0=order)
    nisa.tensor_scalar(dst=upto, data=upto, op0=nl.multiply, operand0=n_f)
    ones, ends, n = _tile((experts, P)), nl.ndarray((P, experts), dtype=nl.float32, buffer=nl.psum), _tile((P, experts))
    nisa.memset(dst=ones, value=1.0)
    nisa.nc_matmul(dst=ends, stationary=ones, moving=upto)
    nisa.tensor_copy(dst=n, src=ends)
    for t in range(me, -(-N // P), 2):
        rows = min(P, N - t * P)
        b, passed, began = _tile((P, 1)), _tile((P, experts)), _tile((P, experts))
        nisa.iota(dst=b, pattern=[[0, 1]], offset=t * P, channel_multiplier=1)
        nisa.tensor_scalar(dst=passed, data=n, op0=nl.less_equal, operand0=b)
        nisa.tensor_tensor(dst=began, data1=passed, data2=n, op=nl.multiply)
        expert, start, row = _tile((P, 1)), _tile((P, 1)), _tile((P, 1))
        nisa.tensor_reduce(dst=expert, op=nl.add, data=passed, axis=1)
        nisa.tensor_reduce(dst=start, op=nl.maximum, data=began, axis=1)
        # row = expert * (T / B) + b - start; past the last block: the empty row
        nisa.tensor_tensor(dst=row, data1=b, data2=start, op=nl.subtract)
        nisa.scalar_tensor_tensor(dst=row, data=expert, op0=nl.multiply, operand0=float(T // B), op1=nl.add, operand1=row)
        nisa.tensor_scalar(dst=row, data=row, op0=nl.minimum, operand0=float(experts * T // B))
        nisa.tensor_scalar(dst=expert, data=expert, op0=nl.minimum, operand0=float(experts - 1))
        for out, value in ((block_expert, expert), (block_start, row)):
            whole = _tile((P, 1), nl.int32)
            nisa.tensor_copy(dst=whole, src=value)
            nisa.dma_copy(dst=out[t * P : t * P + rows, 0:1], src=whole[0:rows], **hw)
    if me == 0:
        whole = _tile((1, 1), nl.int32)
        nisa.tensor_copy(dst=whole, src=n[0:1, experts - 1 : experts])
        nisa.tensor_scalar(dst=whole, data=whole, op0=nl.add, operand0=BLOCKS_A_TRIP - 1)
        nisa.tensor_scalar(dst=whole, data=whole, op0=nl.right_shift, operand0=BLOCKS_A_TRIP.bit_length() - 1)
        nisa.dma_copy(dst=trips, src=whole, **hw)
    for t in (affinities, tokens, block_expert, block_start, trips):
        nisa.core_barrier(t, (0, 1))
    return affinities, tokens, block_expert, block_start, trips

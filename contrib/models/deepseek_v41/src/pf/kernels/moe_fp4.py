# SPDX-License-Identifier: Apache-2.0
"""Routed experts of the prefill on the decode's FP4 records (gk/fp4.py): a chip's 24 experts, a quarter of the
intermediates a rank. The tokens of an expert come in blocks of ``B`` (block_list); a loop runs over the blocks of the
chunk. Each program takes half of the rank's intermediates through gate/up, the programs exchange the gated products,
and each adds its half of the outputs to its half of the result's columns.

The model's own FP8 quantization is applied to the experts' inputs and to the gated products. The inputs arrive
quantized: values of E4M3 times a power of two a block. A power-of-two scale a row therefore keeps them exact, down to
E4M3's subnormals."""

import nki
import nki.isa as nisa
import nki.language as nl

from deepseek_v41_neuron.gk import fp4, moe_chip
from deepseek_v41_neuron.gk.nk import reset_trace_names, unique_name
from deepseek_v41_neuron.pf.kernels.lnc import sync_inputs

from nkilib.core.moe.moe_cte.bwmm_shard_on_I import output_initialization

P, H, EXPERTS, LANE, HALF, G = fp4.P, fp4.H, fp4.EXPERTS, fp4.LANE, fp4.HALF, fp4.GROUPS
_DOWN_CHUNK = 512
BLOCK = 128  # tokens
_BLOCKS_A_TRIP = 2  # emitted together, so that the next block's loads and gate/up overlap the current one's down
_tile = fp4.tile
_SKIP = dict(oob_mode=nisa.oob_mode.skip)  # token -1: an empty place of a block


def _bank(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.psum)


def _fq_fp8_rows(xf, R, D, block=32):
    """In place on fp32 SBUF xf [R, D]: the reference act_quant (e4m3fn, ue8m0 block scales) of each row's blocks
    (as gk/fq.fq_fp8_block: y = cast_e4m3(x / 2s) * 2s, the e4m3fn grid for |x/s| >= 2^-5)."""
    nb = D // block
    xv = xf.reshape((R, nb, block))
    ab = _tile((R, nb, block))
    nisa.activation(dst=ab, op=nl.abs, data=xv)
    amax = _tile((R, nb, 1))
    nisa.tensor_reduce(dst=amax, op=nl.maximum, data=ab, axis=2, keepdims=True)
    nisa.tensor_scalar(dst=amax, data=amax, op0=nl.maximum, operand0=1e-4, op1=nl.multiply, operand1=1.0 / 448.0)
    s = _tile((R, nb, 1))
    nisa.tensor_scalar(dst=s.view(nl.int32), data=amax.view(nl.int32), op0=nl.bitwise_and, operand0=0x7F800000)
    man = _tile((R, nb, 1), nl.int32)
    nisa.tensor_scalar(dst=man, data=amax.view(nl.int32), op0=nl.bitwise_and, operand0=0x7FFFFF)
    nz = _tile((R, nb, 1))
    nisa.tensor_scalar(dst=nz, data=man, op0=nl.greater, operand0=0.0, op1=nl.add, operand1=1.0)
    nisa.tensor_tensor(dst=s, data1=s, data2=nz, op=nl.multiply)
    inv = _tile((R, nb, 1))
    nisa.reciprocal(dst=inv, data=s)
    nisa.tensor_scalar(dst=inv, data=inv, op0=nl.multiply, operand0=0.5)
    nisa.tensor_scalar(dst=s, data=s, op0=nl.multiply, operand0=2.0)
    q8 = _tile((R, nb, block), nl.float8_e4m3)
    nisa.tensor_tensor(dst=q8, data1=xv, data2=inv.broadcast(2, block), op=nl.multiply)
    nisa.tensor_tensor(dst=xv, data1=q8, data2=s.broadcast(2, block), op=nl.multiply)


def _quantize(rows):
    """bf16 [128, H] -> FP8 rows and the fp32 [128, 1] scale: the power of two above the row's largest value / 240."""
    high, low, scale, inverse = (_tile((P, 1)) for _ in range(4))
    nisa.tensor_reduce(dst=high, op=nl.maximum, data=rows, axis=1)
    nisa.tensor_reduce(dst=low, op=nl.minimum, data=rows, axis=1)
    nisa.scalar_tensor_tensor(dst=scale, data=low, op0=nl.multiply, operand0=-1.0, op1=nl.maximum, operand1=high)
    nisa.tensor_scalar(dst=scale, data=scale, op0=nl.maximum, operand0=1e-12, op1=nl.multiply, operand1=1 / 240.0)
    nisa.tensor_scalar(dst=scale.view(nl.int32), data=scale.view(nl.int32), op0=nl.bitwise_and, operand0=0x7F800000)
    nisa.tensor_scalar(dst=scale, data=scale, op0=nl.multiply, operand0=2.0)
    nisa.reciprocal(dst=inverse, data=scale)
    out = _tile((P, H), nl.float8_e4m3)
    nisa.tensor_scalar(dst=out, data=rows, op0=nl.multiply, operand0=inverse)
    return out, scale


def _start(index, hidden, affinities, gate_up, down, tokens, block_expert, block_start, B, limit, unit):
    """A block up to its gated products: (its rows' places, the products, the expanded down weights) for _finish()."""
    me = nl.program_id(0)
    n = B // P  # tiles of 128 tokens
    ids, row_of_block = _tile((P, n), nl.int32), _tile((1, 1), nl.int32)
    nisa.dma_copy(dst=row_of_block, src=block_start.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=index, indirect_dim=0))
    nisa.dma_copy(dst=ids.ap(pattern=[[n, P], [1, n]]),
                  src=tokens.reshape((tokens.shape[0] // B, B)).ap(
                      pattern=[[1, P], [P, n]], offset=0, scalar_offset=row_of_block, indirect_dim=0),
                  dge_mode=nisa.dge_mode.hwdge)
    expert, spread, spread_f = _tile((1, 1), nl.int32), _tile((P, 1), nl.int32), _tile((P, 1))
    nisa.dma_copy(dst=expert, src=block_expert.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=index, indirect_dim=0))
    nisa.dma_copy(dst=spread, src=block_expert.ap(pattern=[[0, P], [1, 1]], offset=0, scalar_offset=index, indirect_dim=0))
    nisa.tensor_copy(dst=spread_f, src=spread)

    # the weights
    A, GW, DW = fp4.INPUT_TILES, fp4.GATE_UP_WORDS, fp4.DOWN_WORDS
    at = dict(scalar_offset=expert, indirect_dim=0)
    gate_up_records, down_records = _tile((P, A, GW), nl.uint32), _tile((G, DW), nl.uint32)
    nisa.dma_copy(dst=gate_up_records, src=gate_up.ap(pattern=[[A * GW, P], [GW, A], [1, GW]], offset=me * P * A * GW, **at),
                  **fp4.LOAD)
    nisa.dma_copy(dst=down_records, src=down.ap(pattern=[[DW, G], [1, DW]], offset=me * G * DW, **at), **fp4.LOAD)
    wide = [_tile((P, 8, 2 * HALF), fp4.WEIGHT) for _ in range(A)]
    for a in range(A):
        fp4.expand(fp4.words(wide[a]), gate_up_records[0:P, a, 0:GW], unique_name("fp4_gate_up"))
    down_wide = _tile((G, 8, LANE), fp4.WEIGHT)
    fp4.expand(fp4.words(down_wide), down_records, unique_name("fp4_down"))

    # the block's rows
    places, rows, gated = [], [], []
    for t in range(n):
        place, row = _tile((P, 1), nl.int32), _tile((P, H), nl.bfloat16)
        nisa.tensor_copy(dst=place, src=ids[0:P, t : t + 1])
        nisa.memset(dst=row, value=0.0)
        nisa.dma_copy(dst=row, src=hidden.ap([[H, P], [1, H]], offset=0, vector_offset=place, indirect_dim=0), **_SKIP)
        places.append(place)
        rows.append(row)
    for place, row in zip(places, rows):
        quantized, scale = _quantize(row)
        xq = fp4.input_major(quantized, unit)
        entry_f, entry, weight, weight_f = _tile((P, 1)), _tile((P, 1), nl.int32), _tile((P, 1), nl.bfloat16), _tile((P, 1))
        nisa.tensor_copy(dst=entry_f, src=place)
        nisa.tensor_scalar(dst=entry_f, data=entry_f, op0=nl.multiply, operand0=float(EXPERTS), op1=nl.add, operand1=spread_f)
        nisa.tensor_copy(dst=entry, src=entry_f)
        nisa.memset(dst=weight, value=0.0)
        nisa.dma_copy(dst=weight, src=affinities.ap([[1, P], [1, 1]], offset=0, vector_offset=entry, indirect_dim=0), **_SKIP)
        nisa.tensor_copy(dst=weight_f, src=weight)
        gate, up = fp4.unscaled(fp4.gate_up_sums(xq, lambda a: wide[a]), scale)
        fp4.gated(gate, up, weight_f, limit)
        _fq_fp8_rows(up, P, HALF)
        mine, peer = _tile((P, HALF), nl.bfloat16), _tile((P, HALF), nl.bfloat16)
        nisa.tensor_copy(dst=mine, src=up)
        nisa.sendrecv(src=mine, dst=peer, send_to_rank=1 - me, recv_from_rank=1 - me)
        products = _tile((P, 2 * HALF), nl.bfloat16)
        nisa.tensor_copy(dst=products[0:P, me * HALF : (me + 1) * HALF], src=mine)
        nisa.tensor_copy(dst=products[0:P, (1 - me) * HALF : (2 - me) * HALF], src=peer)
        gated.append(products)
    return places, gated, down_wide


def _finish(state, out):
    """The down projection of a block, added to its rows of the result."""
    me = nl.program_id(0)
    places, gated, down_wide = state
    sums = []
    for place in places:
        total = _tile((P, LANE), nl.bfloat16)
        nisa.memset(dst=total, value=0.0)
        nisa.dma_copy(dst=total, src=out.ap([[H, P], [1, LANE]], offset=me * LANE, vector_offset=place, indirect_dim=0), **_SKIP)
        sums.append(total)

    for products, total in zip(gated, sums):
        h = _tile((G, 8, P), nl.bfloat16)
        for r in range(8):
            bank = _bank((G, P), nl.bfloat16)
            nisa.nc_transpose(dst=bank, data=products.reshape((P, G, 8)).select(dim=2, index=r))
            nisa.tensor_copy(dst=h[0:G, r, 0:P], src=bank)
        chunks = range(LANE // _DOWN_CHUNK)
        banks = [_bank((P, _DOWN_CHUNK)) for _ in chunks]
        for r in range(8):
            for c in chunks:
                nisa.nc_matmul(dst=banks[c], stationary=h[0:G, r, 0:P],
                               moving=fp4.row(down_wide, r, c * _DOWN_CHUNK, (c + 1) * _DOWN_CHUNK), accumulate=r > 0)
        for c in chunks:
            part = total[0:P, c * _DOWN_CHUNK : (c + 1) * _DOWN_CHUNK]
            nisa.tensor_tensor(dst=part, data1=part, data2=banks[c], op=nl.add)
    for place, total in zip(places, sums):
        nisa.dma_copy(dst=out.ap([[H, P], [1, LANE]], offset=me * LANE, vector_offset=place, indirect_dim=0), src=total, **_SKIP)


@nki.jit
def moe_fp4_rows_kernel(hidden, affinities, rows, gate_up, down, slots: int, limit: float):
    """The experts' output for 128 rows only, as the decode evaluates them (moe_chip.py: the active experts one after the
    other, each on all the rows): hidden [T, H] bf16, affinities [T, 24] bf16, rows int32 [128, 1], the places of the rows
    (repeated places hold equal rows). Returns [T, H] bf16, zero elsewhere.

    The decoder layers of a prompt's end need the last 128 positions, but come in steps of 512 rows. Block by block
    (moe_fp4_kernel) such a step costs as much as 2,048 rows: a block an expert at least."""
    if nl.num_programs(axes=0) != 2:
        raise ValueError("the FP4 expert kernel needs two programs a rank")
    reset_trace_names()
    sync_inputs(hidden, affinities, rows)
    me = nl.program_id(0)
    out = nl.ndarray(hidden.shape, dtype=hidden.dtype, buffer=nl.shared_hbm, name="moe_output")
    output_initialization(out)
    place, x = _tile((P, 1), nl.int32), _tile((P, H), nl.bfloat16)
    raw, weights = _tile((P, EXPERTS), nl.bfloat16), _tile((P, EXPERTS))
    nisa.dma_copy(dst=place, src=rows)
    nisa.dma_copy(dst=x, src=hidden.ap([[H, P], [1, H]], offset=0, vector_offset=place, indirect_dim=0))
    nisa.dma_copy(dst=raw, src=affinities.ap([[EXPERTS, P], [1, EXPERTS]], offset=0, vector_offset=place, indirect_dim=0))
    nisa.tensor_copy(dst=weights, src=raw)
    quantized, scale = _quantize(x)
    y = moe_chip.expert_rows(fp4.input_major(quantized, fp4.identity()), scale, gate_up, down, moe_chip.order(weights),
                             slots, limit, quantize=lambda products: _fq_fp8_rows(products, P, HALF))
    nisa.dma_copy(dst=out.ap([[H, P], [1, LANE]], offset=me * LANE, vector_offset=place, indirect_dim=0), src=y)
    nisa.core_barrier(out, (0, 1))
    return out


@nki.jit
def moe_fp4_kernel(trips, hidden, affinities, gate_up, down, tokens, block_expert, block_start, B: int, limit: float):
    """hidden [T, H] bf16; gate_up, down: fp4.GATE_UP_SHAPE / DOWN_SHAPE uint8; the others: dispatch.dispatch_kernel.
    Returns [T, H] bf16."""
    N = block_expert.shape[0]
    if nl.num_programs(axes=0) != 2 or B % P or N % _BLOCKS_A_TRIP:
        raise ValueError("the FP4 expert kernel needs two programs a rank, blocks of whole 128-token tiles and an even "
                         "number of them")
    reset_trace_names()
    sync_inputs(trips, hidden, affinities, tokens, block_expert, block_start)
    out = nl.ndarray(hidden.shape, dtype=hidden.dtype, buffer=nl.shared_hbm, name="moe_output")
    output_initialization(out)
    unit = fp4.identity()
    loaded, count = _tile((1, 1), nl.int32), _tile((1, 1), nl.int32)
    nisa.dma_copy(dst=loaded, src=trips)
    nisa.tensor_scalar(dst=count, data=loaded, op0=nl.add, operand0=0)  # a register load does not wait for a DMA
    times = nisa.register_alloc()
    nisa.register_load(times, count)
    index = _tile((1, 1), nl.int32)
    nisa.memset(index, value=0)
    gate_up, down = gate_up.view(nl.uint32), down.view(nl.uint32)

    def body(_):
        started = None
        for u in range(_BLOCKS_A_TRIP):  # the last one may lie beyond the blocks to run: it has no tokens
            block = _tile((1, 1), nl.int32)
            nisa.tensor_scalar(dst=block, data=index, op0=nl.add, operand0=u)
            following = _start(block, hidden, affinities, gate_up, down, tokens, block_expert, block_start, B, limit, unit)
            if started is not None:
                _finish(started, out)
            started = following
        _finish(started, out)  # after the store of the block before: the blocks may share rows
        nisa.core_barrier(out, (0, 1))
        nisa.tensor_scalar(dst=index, data=index, op0=nl.add, operand0=_BLOCKS_A_TRIP)
        nisa.core_barrier(index, (0, 1))

    nl.fori_loop(0, times, body)
    return out

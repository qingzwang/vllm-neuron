# SPDX-License-Identifier: Apache-2.0
"""A decode MoE layer on 64 ranks (Trn2 LNC2).

``x_shard``: the rank's 2 rows [2, H] bf16 in shared HBM, program p writes and reads columns [p H / 2, (p + 1) H / 2). Returns
the layer's output [2, H] in the same form; the norm before the layer is applied inside.

  1. Router: both programs normalise the rows and multiply half of the inputs, then exchange the partial logits.
     scores = sqrt(softplus(logits)), the top k of scores + bias are selected, their weights are scores / sum * route_scale.
     The normed rows are quantised to FP8 with one scale a row and program.
  2. One all-gather of the packed rows (FP8 values, scales, routing weights) over the 64 ranks: 128 rows.
  3. Routed experts. Target: a chip's 24 experts in FP4, a quarter of each a rank, only those that a live row selects
     (moe_chip.py). Drafter: the rank's 2 whole experts in FP8 on every row, unselected rows weigh 0 (expert_mlp.py).
  4. Shared expert: a 64th of its 2304 intermediates a rank, on all rows, added to the routed part.
  5. A reduce-scatter over the 64 ranks returns each rank its own 2 rows.

The two programs of a rank are traced separately and share buffers by name: the outermost kernel must call
``reset_trace_names`` first, or they would use different ones."""

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from deepseek_v41_neuron.gk import fq
from deepseek_v41_neuron.gk import fp4 as _fp4
from deepseek_v41_neuron.gk import moe_chip as _chip
from deepseek_v41_neuron.gk.expert_mlp import expert_rows_lnc2
from deepseek_v41_neuron.gk.nk import mlp_tkg_gate_up_projection as _gate_up_proj
from deepseek_v41_neuron.gk.nk import w8a8_quant as _w8a8_mod
from deepseek_v41_neuron.gk.nk import DeepseekV3RouterShape
from deepseek_v41_neuron.gk.nk import (
    _add_selection_bias,
    _select_top_experts,
)
from deepseek_v41_neuron.gk.nk import (
    load_gamma_broadcast,
    rmsnorm_inplace,
    transpose_into_k_tiles,
)
from deepseek_v41_neuron.gk.nk import kernel_assert
from deepseek_v41_neuron.gk.nk import unique_name

from deepseek_v41_neuron.gk.nk import mlp_tkg_down_projection as _down_mod

_ERROR_PREFIX = "[DSv4.1 MoE Decode Layer]"


def _clamp_fused(tensor, lower_limit, upper_limit):
    """perf: the SwiGLU clamp as ONE tensor_scalar (min then max in the same instruction: identical values to the
    two-instruction projection_utils._clamp_lower_upper_limit)."""
    if upper_limit is not None and lower_limit is not None:
        nisa.tensor_scalar(data=tensor, dst=tensor, op0=nl.minimum, operand0=upper_limit, op1=nl.maximum,
                           operand1=lower_limit)
    elif upper_limit is not None:
        nisa.tensor_scalar(data=tensor, dst=tensor, op0=nl.minimum, operand0=upper_limit)
    elif lower_limit is not None:
        nisa.tensor_scalar(data=tensor, dst=tensor, op0=nl.maximum, operand0=lower_limit)


_gate_up_proj._clamp_lower_upper_limit = _clamp_fused


class _ScaleBroadcast:
    """Stands in for ``nki.isa`` inside the drafter's expert projections: the scale rows of a weight tile, the same on
    all 128 partitions, load into the 4 partitions that lead a quadrant and a shuffle copies them to the others
    (1/32 of the DMA bytes, the same values)."""

    def __getattr__(self, name):
        return getattr(nisa, name)

    def dma_copy(self, dst, src, **kw):
        if (dst.buffer == nl.sbuf and src.buffer != nl.sbuf and dst.dtype == nl.float32 and len(dst.shape) == 2
                and dst.shape[0] == _P_MAX and dst.shape[1] >= 1024):
            for q in range(4):
                nisa.dma_copy(dst=dst[32 * q:32 * q + 1, :], src=src[0:1, :], **kw)
            nisa.nc_stream_shuffle(dst=dst, src=dst, shuffle_mask=[0] * 32)
            return None
        return nisa.dma_copy(dst=dst, src=src, **kw)


def _with_scale_broadcast(fn):
    saved = (_down_mod.nisa, _gate_up_proj.nisa)
    _down_mod.nisa = _gate_up_proj.nisa = _ScaleBroadcast()
    try:
        return fn()
    finally:
        _down_mod.nisa, _gate_up_proj.nisa = saved


_P_MAX = 128
_PE_COLUMN_TILE_32 = 32
_LNC_CORES = (0, 1)
# sendrecv pipes, distinct from those of the kernel's other parts
_INPUT_PUBLICATION_RELAY_PIPE_ID = 7
_ROUTER_SPLIT_PIPE_ID = 28
# first local routed expert's gate/up chunks prefetched ahead of the EP dispatch
_PREFETCH_CHUNKS = 3
# the auto-alloc gate/up weight tile (mlp_tkg_constants.calculate_gate_up_tiles: min_HTile for FP8)
_GATE_UP_HTILE = 1024


# ---- router ------------------------------------------------------------------------------------------------


def _sqrt_softplus(dst: nl.NkiTensor, logits: nl.NkiTensor, T: int, E: int) -> None:
    """``dst = sqrt(softplus(logits))`` fp32 [T, E], softplus in the overflow-free form
    ``max(x, 0) + log(1 + exp(-|x|))`` (exp of a non-positive argument only)."""
    relu = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=relu, data=logits, op0=nl.maximum, operand0=0.0)
    neg_abs = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)  # x - 2 max(x, 0) = -|x|
    nisa.scalar_tensor_tensor(dst=neg_abs, data=relu, op0=nl.multiply, operand0=-2.0, op1=nl.add, operand1=logits)
    ex = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=ex, op=nl.exp, data=neg_abs)
    nisa.tensor_scalar(dst=ex, data=ex, op0=nl.add, operand0=1.0)
    lg = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=lg, op=nl.log, data=ex)
    nisa.tensor_tensor(dst=lg, data1=lg, data2=relu, op=nl.add)
    nisa.activation(dst=dst, op=nl.sqrt, data=lg)


def _threshold_affinity(scores_sbuf, for_choice_sbuf, routed_scaling_factor: float, shapes) -> nl.NkiTensor:
    """Normalized, scaled affinities of the experts whose ``for_choice`` is at least its top_k-th value
    (without a tie at the top_k-th value that is the max8 / find_index8 selection), fp32 [T, E]."""
    T, E, top_k = shapes.n_tokens, shapes.n_experts, shapes.top_k
    top_vals_sbuf = nl.ndarray((T, 8), dtype=nl.float32, buffer=nl.sbuf)
    nisa.max8(dst=top_vals_sbuf, src=for_choice_sbuf)
    gathered_sbuf = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=gathered_sbuf,
        data=for_choice_sbuf,
        op0=nl.greater_equal,
        operand0=top_vals_sbuf[:, top_k - 1 : top_k],
        op1=nl.multiply,
        operand1=scores_sbuf,
    )
    weight_sum_sbuf = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=weight_sum_sbuf, op=nl.add, data=gathered_sbuf, axis=1, keepdims=True)
    nisa.tensor_scalar(dst=weight_sum_sbuf, data=weight_sum_sbuf, op0=nl.add, operand0=1e-20)
    nisa.reciprocal(dst=weight_sum_sbuf, data=weight_sum_sbuf)
    affinity_sbuf = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=affinity_sbuf,
        data=gathered_sbuf,
        op0=nl.multiply,
        operand0=weight_sum_sbuf,
        op1=nl.multiply,
        operand1=float(routed_scaling_factor),
    )
    return affinity_sbuf


def _route_program0(scores, router_bias, expert_index, T, E, top_k, routed_scaling_factor) -> nl.NkiTensor:
    """noaux top_k routing of fp32 [T, E] scores; writes the [T, top_k] int32 index to ``expert_index`` (HBM) and
    returns the dense [T, E] bf16 affinities in SBUF."""
    shapes = DeepseekV3RouterShape(
        n_tokens=T, hidden=_P_MAX, n_experts=E, n_group=1, topk_group=1, top_k=top_k,
        normed_h_major=False, weight_h_major=True, dtype=nl.bfloat16,
    )
    for_choice = _add_selection_bias(scores, router_bias, shapes)
    affinity = _threshold_affinity(scores, for_choice, routed_scaling_factor, shapes)
    affinity_bf16 = nl.ndarray((T, E), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=affinity_bf16, src=affinity)
    idx = _select_top_experts(for_choice, shapes)
    idx_i32 = nl.ndarray((T, top_k), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=idx_i32, src=idx[:, 0:top_k])
    nisa.dma_copy(dst=expert_index, src=idx_i32)
    return affinity_bf16


def _router_partial_logits(w: nl.NkiTensor, T: int, E: int, n_k: int, x_tiles2d: nl.NkiTensor) -> nl.NkiTensor:
    """[T, E] fp32 partial logits over ``n_k`` k-tiles (x_tiles2d [P, n_k * T], k-tile k in columns [k T, (k+1) T);
    w [P, n_k, E]), band-packed on the PE (T rows use a 32/64-column tile)."""
    column_tile = _PE_COLUMN_TILE_32
    n_bands = _P_MAX // column_tile
    logits_psum = nl.ndarray((_P_MAX, E), dtype=nl.float32, buffer=nl.psum)
    for h_tile in nl.affine_range(n_k):
        band_offset = (h_tile % n_bands) * column_tile
        nisa.nc_matmul(
            dst=logits_psum[nl.ds(band_offset, T), :],
            stationary=x_tiles2d[0:_P_MAX, nl.ds(h_tile * T, T)],
            moving=w.select(dim=1, index=h_tile),
            tile_position=(0, band_offset),
            tile_size=(_P_MAX, column_tile),
            accumulate=(h_tile >= n_bands),
        )
    logits_sbuf = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=logits_sbuf, src=logits_psum[0:T, :])
    for band in range(1, min(n_k, n_bands)):
        nisa.tensor_tensor(dst=logits_sbuf, data1=logits_sbuf, data2=logits_psum[nl.ds(band * column_tile, T), :],
                           op=nl.add)
    return logits_sbuf


def _quant_lane_to_packed(cols, packed_shared, lane, T, H, W, dtype, scaled_by=None):
    """One PNC lane's FP8 row quantization for the FP8 dispatch into its columns of ``packed_shared``: fp8 words
    [lane*H/4, (lane+1)*H/4) and the fp32 scale at words [H/2 + 2*lane, H/2 + 2*lane + 2).
    scaled_by: the row columns whose largest value sets the scale (default: the lane's own)."""
    scaled_by = cols if scaled_by is None else scaled_by
    Hh = H // 2
    pk = nl.ndarray((T, W), dtype=dtype, buffer=nl.sbuf)
    pk_f8 = pk.view(nl.float8_e4m3)
    pk_f32 = pk.view(nl.float32)
    hi = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    lo = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=hi, op=nl.maximum, data=scaled_by, axis=1)
    nisa.tensor_reduce(dst=lo, op=nl.minimum, data=scaled_by, axis=1)
    amax = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=amax, data=lo, op0=nl.multiply, operand0=-1.0, op1=nl.maximum, operand1=hi)
    sc = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sc, data=amax, op0=nl.maximum, operand0=1e-12, op1=nl.multiply,
                       operand1=1.0 / _w8a8_mod.FP8_MAX)
    inv = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=inv, data=sc)
    nisa.tensor_scalar(dst=pk_f8[0:T, lane * Hh : (lane + 1) * Hh], data=cols, op0=nl.multiply, operand0=inv)
    nisa.tensor_copy(dst=pk_f32[0:T, H // 4 + lane : H // 4 + lane + 1], src=sc)
    w0 = lane * (H // 4)
    nisa.dma_copy(dst=packed_shared[0:T, w0 : w0 + H // 4], src=pk[0:T, w0 : w0 + H // 4])
    s0 = H // 2 + 2 * lane
    nisa.dma_copy(dst=packed_shared[0:T, s0 : s0 + 2], src=pk[0:T, s0 : s0 + 2])


def _spread_front(x, gamma, packed_shared, T, H, W, eps):
    """The rows' norm, FP8 quantization and router operand from this program's row x [P, 1, H / P], spread over the
    partitions. Writes the FP8 row and its scale (twice: both lanes') to ``packed_shared``; returns the router's operand
    [P, H / P / 2 * T]: this program's half of the columns of every partition, of both rows."""
    me, h = nl.program_id(0), H // _P_MAX
    g = nl.ndarray((_P_MAX, h), dtype=gamma.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=g, src=gamma.ap(pattern=[[h, _P_MAX], [1, h]], offset=0), dge_mode=nisa.dge_mode.none)
    y = fq.rmsnorm_spread(x.reshape((_P_MAX, h)), g, eps)
    mine, peer = (nl.ndarray((_P_MAX, h // 2), dtype=y.dtype, buffer=nl.sbuf) for _ in range(2))
    nisa.tensor_copy(dst=mine, src=y[0:_P_MAX, (1 - me) * (h // 2) : (2 - me) * (h // 2)])
    nisa.sendrecv(src=mine, dst=peer, send_to_rank=1 - me, recv_from_rank=1 - me, pipe_id=_INPUT_PUBLICATION_RELAY_PIPE_ID)
    both = nl.ndarray((_P_MAX, h // 2, T), dtype=y.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=both[0:_P_MAX, 0 : h // 2, me], src=y[0:_P_MAX, me * (h // 2) : (me + 1) * (h // 2)])
    nisa.tensor_copy(dst=both[0:_P_MAX, 0 : h // 2, 1 - me], src=peer)
    scale, inverse = fq.fp8_scale_spread(y, _w8a8_mod.FP8_MAX)
    q = nl.ndarray((_P_MAX, h), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=q, data=y, op0=nl.multiply, operand0=inverse)
    nisa.dma_copy(dst=packed_shared.ap(pattern=[[h // 2, _P_MAX], [1, h // 2]], offset=me * W), src=q.view(packed_shared.dtype))
    pair = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
    for i in range(2):
        nisa.tensor_copy(dst=pair[0:1, i : i + 1], src=scale[0:1, 0:1])
    nisa.dma_copy(dst=packed_shared[me : me + 1, H // 2 : H // 2 + 4], src=pair.view(packed_shared.dtype))
    return both.reshape((_P_MAX, h // 2 * T))


# ---- LNC2 data movement --------------------------------------------------------------------------------------


def _assemble_full_input_lnc2(x_shard: nl.NkiTensor, rows: int, columns: int) -> nl.NkiTensor:
    """The full lane-owned input rows on both PNCs: own half from HBM, the peer's over sendrecv."""
    program_id = nl.program_id(0)
    half = columns // len(_LNC_CORES)
    owned_sb = nl.ndarray((rows, half), dtype=x_shard.dtype, buffer=nl.sbuf)
    peer_sb = nl.ndarray((rows, half), dtype=x_shard.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=owned_sb, src=x_shard[0:rows, program_id * half : (program_id + 1) * half])
    nisa.sendrecv(src=owned_sb, dst=peer_sb, send_to_rank=1 - program_id, recv_from_rank=1 - program_id,
                  pipe_id=_INPUT_PUBLICATION_RELAY_PIPE_ID)
    full_sb = nl.ndarray((_P_MAX, columns), dtype=x_shard.dtype, buffer=nl.sbuf)
    if program_id == 0:
        nisa.tensor_copy(dst=full_sb[0:rows, 0:half], src=owned_sb)
        nisa.tensor_copy(dst=full_sb[0:rows, half:columns], src=peer_sb)
    else:
        nisa.tensor_copy(dst=full_sb[0:rows, half:columns], src=owned_sb)
        nisa.tensor_copy(dst=full_sb[0:rows, 0:half], src=peer_sb)
    return full_sb


def _all_gather_shared_lnc2(src: nl.NkiTensor, dst_rows: int, replica_group: ReplicaGroup, name: str):
    """AllGather rows directly between shared-HBM tensors (both programs issue it), core-barriered."""
    src_rows, columns = src.shape
    kernel_assert(dst_rows == src_rows * len(replica_group._value[0]), f"{_ERROR_PREFIX} {name}: bad gather rows")
    dst = nl.ndarray((dst_rows, columns), dtype=src.dtype, buffer=nl.shared_hbm, name=unique_name(name))
    ncc.all_gather(srcs=[src], dsts=[dst], replica_group=replica_group, collective_dim=0)
    nisa.core_barrier(data=dst, cores=_LNC_CORES)
    return dst


def _copy_columns_private(src: nl.NkiTensor, column: int, columns: int, name: str) -> nl.NkiTensor:
    """Each PNC's contiguous private copy of ``columns`` columns from ``column`` of the (barrier-complete) rows."""
    rows = src.shape[0]
    kernel_assert(rows <= _P_MAX, f"{_ERROR_PREFIX} {name} rows must be <= {_P_MAX}")
    out = nl.ndarray((rows, columns), dtype=src.dtype, buffer=nl.private_hbm, name=unique_name(name))
    nisa.dma_copy(dst=out, src=src[0:rows, column : column + columns])
    return out


def _load_hidden_lane_lnc2(gathered_f8: nl.NkiTensor) -> nl.NkiTensor:
    """This PNC's H/2 lane of the gathered FP8 rows as moe_tkg's ``[H0, T, H1/2]`` hidden (H0_T_H1)."""
    rows, hidden = gathered_f8.shape
    h1_shard = hidden // (_P_MAX * len(_LNC_CORES))
    view = gathered_f8.reshape_dim(dim=1, shape=(len(_LNC_CORES), _P_MAX, h1_shard)).permute(dims=(2, 0, 1, 3))
    hidden_sb = nl.ndarray((_P_MAX, rows, h1_shard), dtype=gathered_f8.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=hidden_sb, src=view.select(dim=2, index=nl.program_id(0)))
    return hidden_sb


def _fp8_dispatch_act_lnc2(hidden_f8, packed_ep, H, T_ep, io_dtype):
    """FP8 dispatch: this PNC's gathered FP8 lane [128, T, H1] and its scale column -> the W8A8 activation
    (xq [128, K, T], s [T, 1]) registered for a stand-in io-dtype hidden of the same shape, which the expert calls
    take instead (their gate/up projections read only the activation; any other read of it fails the trace)."""
    P, T, K = hidden_f8.shape
    xq = nl.ndarray((P, K, T), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    nisa.tensor_copy(dst=xq, src=hidden_f8.permute((0, 2, 1)))
    s_col = nl.ndarray((T_ep, 1), dtype=nl.float32, buffer=nl.sbuf)
    pid = nl.program_id(0)
    nisa.dma_copy(dst=s_col, src=packed_ep.view(nl.float32)[0:T_ep, H // 4 + pid : H // 4 + pid + 1])
    stand_in = nl.ndarray((P, T, K), dtype=io_dtype, buffer=nl.sbuf)
    _w8a8_mod._cache[id(stand_in)] = (stand_in, xq, s_col)
    _w8a8_mod.REQUIRED.add(id(stand_in))
    return stand_in


def _fp8_dispatch_act_pe_lnc2(packed_ep, H, T_ep, io_dtype):
    """perf: _load_hidden_lane_lnc2 + _fp8_dispatch_act_lnc2 without the 20-byte-packet DMA: this PNC's lane of the
    gathered FP8 rows loads row-major (one 2.5 KB run a row), goes to bf16 (exact), and 20 PE transposes of the
    stride-20 column sets give xq [128 (h0), K = 20, T] directly (back to FP8: exact, the values are FP8's)."""
    pid = nl.program_id(0)
    Hh = H // len(_LNC_CORES)
    K = Hh // _P_MAX
    rows = nl.ndarray((T_ep, Hh), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    nisa.dma_copy(dst=rows, src=packed_ep.view(nl.float8_e4m3)[0:T_ep, pid * Hh:(pid + 1) * Hh])
    rows_bf = nl.ndarray((T_ep, Hh), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rows_bf, src=rows)
    xq = nl.ndarray((_P_MAX, K, T_ep), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    G = 8  # transposes a PSUM bank (8 x 128 bf16 = 2 KB a partition)
    for k0 in range(0, K, G):
        g = min(G, K - k0)
        tp = nl.ndarray((_P_MAX, G, T_ep), dtype=nl.bfloat16, buffer=nl.psum)
        for j in range(g):
            nisa.nc_transpose(dst=tp[0:_P_MAX, j, 0:T_ep],
                              data=rows_bf.ap(pattern=[[Hh, T_ep], [K, _P_MAX]], offset=k0 + j))
        nisa.tensor_copy(dst=xq[0:_P_MAX, k0:k0 + g, 0:T_ep], src=tp[0:_P_MAX, 0:g, 0:T_ep])
    s_col = nl.ndarray((T_ep, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=s_col, src=packed_ep.view(nl.float32)[0:T_ep, H // 4 + pid : H // 4 + pid + 1])
    stand_in = nl.ndarray((_P_MAX, T_ep, K), dtype=io_dtype, buffer=nl.sbuf)
    _w8a8_mod._cache[id(stand_in)] = (stand_in, xq, s_col)
    _w8a8_mod.REQUIRED.add(id(stand_in))
    return stand_in


@nki.jit
def _prefetch_first_expert(routed_gate_up_weights, H, n_chunks):
    """The first local routed expert's first n_chunks gate/up chunks, issued now, for the routed call's first
    gate/up projection to take (mlp_tkg_gate_up_projection.prefetch_gate_up_tiles)."""
    h_shard = H // len(_LNC_CORES)
    return _gate_up_proj.prefetch_gate_up_tiles(
        routed_gate_up_weights.select(dim=0, index=0),
        H0=128,
        H_per_shard=h_shard,
        h_shard_offset=nl.program_id(0) * h_shard,
        HTile=_GATE_UP_HTILE,
        n_chunks=n_chunks,
    )


def _row_moe_tkg_lnc2(hidden_sb, gate_up, gate_up_scale, down, down_scale, affinities, expert_index, rank_id,
                      swiglu_limit: float, on_expert=None, gate_up_rings: int = 1):
    """The local experts, row-FP8, on this PNC's [H0, T, H1/2] hidden half, tokens stationary in both projections,
    returning this PNC's row-major [T, H/2] output half in SBUF (expert_mlp.py); ``swiglu_limit`` > 0 clamps
    gate <= limit and |up| <= limit before SiLU(gate) * up."""
    return expert_rows_lnc2(hidden_sb, gate_up, gate_up_scale, down, down_scale, affinities, expert_index, rank_id,
                            swiglu_limit, on_expert=on_expert, gate_up_rings=gate_up_rings)


def _tp_group_row_mask_lnc2(rank_id: nl.NkiTensor, tp_size: int, t_shard: int, rows: int) -> nl.NkiTensor:
    """``[rows, 1]`` bf16 SBUF: 1 on the EP-gathered rows of this rank's TP group (contiguous tp_size-rank blocks,
    rank-major gather), else 0. tp_size == ep_size: all ones."""
    for value in (tp_size, t_shard):
        kernel_assert(value & (value - 1) == 0, f"{_ERROR_PREFIX} the TP-group row mask needs power-of-two sizes")
    kernel_assert(rows <= _P_MAX, f"{_ERROR_PREFIX} the TP-group row mask needs one partition tile")
    log_tp, log_t = tp_size.bit_length() - 1, t_shard.bit_length() - 1
    group_sb = nl.ndarray((rows, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.dma_copy(dst=group_sb, src=rank_id.ap(pattern=[[0, rows], [1, 1]], offset=0))
    nisa.tensor_scalar(dst=group_sb, data=group_sb, op0=nl.right_shift, operand0=log_tp)
    row_sb = nl.ndarray((rows, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.iota(row_sb, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    owner_sb = nl.ndarray((rows, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=owner_sb, data=row_sb, op0=nl.right_shift, operand0=log_t + log_tp)
    mask = nl.ndarray((rows, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=mask, data1=owner_sb, data2=group_sb, op=nl.equal)
    return mask


def _reduce_scatter_rows_lnc2(partial: nl.NkiTensor, output_rows: int, replica_group: ReplicaGroup, name: str,
                              rs_hook=None):
    """ReduceScatter a shared-HBM [group * output_rows, H] partial by token-owning rank, core-barriered."""
    input_rows, hidden = partial.shape
    group_size = len(replica_group._value[0])
    kernel_assert(input_rows == output_rows * group_size, f"{_ERROR_PREFIX} {name}: bad reduce-scatter rows")
    flat = output_rows * hidden
    reduced = nl.ndarray((1, flat), dtype=partial.dtype, buffer=nl.shared_hbm, name=unique_name(f"{name}_collective"))
    ncc.reduce_scatter(srcs=[partial.reshape((group_size, flat))], dsts=[reduced], op=nl.add,
                       replica_group=replica_group, collective_dim=0)
    if rs_hook is not None:  # perf: independent work emitted into the collective's wait
        rs_hook()
    nisa.core_barrier(data=reduced, cores=_LNC_CORES)
    return reduced.reshape((output_rows, hidden))


# ---- validation ----------------------------------------------------------------------------------------------


def _validate(T_shard, H, E, E_L, I, I_sh, ep_size, tp_size, top_k, ep_replica_group, tp_replica_group, x_shard,
              router_weights, router_bias, gate_up, gate_up_scale, down, down_scale, sh_gate_up, sh_gate_up_scale,
              sh_down, sh_down_scale):
    n_programs = nl.num_programs(axes=0) if nl.program_ndim() != 0 else 1
    kernel_assert(n_programs == 2, f"{_ERROR_PREFIX} requires LNC=2, got {n_programs} programs")
    kernel_assert(x_shard.dtype == nl.bfloat16, f"{_ERROR_PREFIX} activations must be bf16")
    kernel_assert(router_weights.dtype == nl.bfloat16 and tuple(router_weights.shape) == (H, E),
                  f"{_ERROR_PREFIX} router weights must be [H, E] bf16")
    kernel_assert(router_bias.dtype == nl.float32 and tuple(router_bias.shape) == (1, E),
                  f"{_ERROR_PREFIX} router bias must be [1, E] fp32")
    # split MoE head + FP8 dispatch shape requirements
    kernel_assert(H % (4 * _P_MAX) == 0, f"{_ERROR_PREFIX} H={H} must be a multiple of 512 (even k-tiles a lane)")
    kernel_assert(T_shard % 2 == 0 and T_shard * ep_size <= _P_MAX,
                  f"{_ERROR_PREFIX} T_shard={T_shard} must be even and T_ep <= 128")
    kernel_assert(E <= 512 and E % 8 == 0, f"{_ERROR_PREFIX} E={E} must be <= 512 and a multiple of 8")
    kernel_assert(1 < top_k <= 8, f"{_ERROR_PREFIX} top_k={top_k} must be in [2, 8]")
    kernel_assert((H // 2 + 4 + E) % 2 == 0, f"{_ERROR_PREFIX} FP8 dispatch row must be an even word count")
    kernel_assert(E == E_L * ep_size, f"{_ERROR_PREFIX} E={E} != E_L={E_L} * ep_size={ep_size}")
    kernel_assert(ep_size % tp_size == 0, f"{_ERROR_PREFIX} ep_size must be a multiple of tp_size")
    for w, s, name in ((gate_up, gate_up_scale, "routed"), (sh_gate_up, sh_gate_up_scale, "shared")):
        kernel_assert(w.dtype == nl.float8_e4m3, f"{_ERROR_PREFIX} {name} gate/up weights must be float8_e4m3")
        kernel_assert(s.dtype == nl.float32 and tuple(s.shape) == (w.shape[0], 2, w.shape[-1]),
                      f"{_ERROR_PREFIX} {name} gate/up scales must be ROW [E, 2, I] fp32")
    kernel_assert(tuple(down.shape) == (E_L, I, H) and down.dtype == nl.float8_e4m3,
                  f"{_ERROR_PREFIX} routed down weights must be [E_L, I, H] float8_e4m3")
    kernel_assert(tuple(down_scale.shape) == (E_L, H) and down_scale.dtype == nl.float32,
                  f"{_ERROR_PREFIX} routed down scales must be ROW [E_L, H] fp32")
    kernel_assert(tuple(sh_down.shape) == (1, I_sh, H) and sh_down.dtype == nl.float8_e4m3,
                  f"{_ERROR_PREFIX} shared down weights must be [1, I_sh, H] float8_e4m3")
    kernel_assert(tuple(sh_down_scale.shape) == (1, H) and sh_down_scale.dtype == nl.float32,
                  f"{_ERROR_PREFIX} shared down scales must be ROW [1, H] fp32")
    kernel_assert(ep_replica_group._value == [list(range(ep_size))],
                  f"{_ERROR_PREFIX} EP group must list all {ep_size} ranks in order")
    kernel_assert(tp_replica_group._value == [list(range(d * tp_size, (d + 1) * tp_size))
                                              for d in range(ep_size // tp_size)],
                  f"{_ERROR_PREFIX} TP groups must be consecutive blocks of {tp_size}")


# ---- the layer -----------------------------------------------------------------------------------------------


def dsv41_moe_decode_layer(
    gamma: nl.NkiTensor,  # [1, H] bf16 (ffn_norm.weight)
    router_weights: nl.NkiTensor,  # [H, E] bf16 (gate.weight^T)
    router_bias: nl.NkiTensor,  # [1, E] fp32 (gate.bias)
    routed_gate_up_weights: nl.NkiTensor,  # target: FP4 records (fp4.py); drafter: [E_L, H, 2, I] float8_e4m3
    routed_down_weights: nl.NkiTensor,  # target: FP4 records; drafter: [E_L, I, H] float8_e4m3 (w2^T)
    shared_gate_up_weights: nl.NkiTensor,  # [1, H, 2, I_sh] float8_e4m3 (this rank's slice)
    shared_gate_up_weights_scale: nl.NkiTensor,  # [1, 2, I_sh] fp32
    shared_down_weights: nl.NkiTensor,  # [1, I_sh, H] float8_e4m3
    shared_down_weights_scale: nl.NkiTensor,  # [1, H] fp32
    rank_id: nl.NkiTensor,  # [1, 1] uint32
    shared_rank_id: nl.NkiTensor,  # [1, 1] uint32 zero
    ep_replica_group: ReplicaGroup,
    tp_replica_group: ReplicaGroup,
    ep_size: int,
    tp_size: int,
    top_k: int,
    eps: float,
    routed_scaling_factor: float,
    swiglu_limit: float,
    x_tile: nl.NkiTensor = None,  # target: this program's row [128, 1, H / 128] in SBUF
    chip: dict = None,  # target: the chip's active experts on sliced weights (moe_chip.py): slots, live, q_in_chip, identity
    x_shard: nl.NkiTensor = None,  # drafter: [T_shard, H] bf16, lane-owned shared HBM
    routed_gate_up_weights_scale: nl.NkiTensor = None,  # drafter: [E_L, 2, I] fp32
    routed_down_weights_scale: nl.NkiTensor = None,  # drafter: [E_L, H] fp32
    rs_hook=None,  # emits independent work into the wait of the reduce-scatter
    expert_hook=None,  # called once an expert: independent work between the experts
):
    """One MoE layer; returns the MLP delta [T_shard, H] of this rank's rows (shared HBM, core-barriered).

    Two forms. The target gives ``x_tile`` and ``chip``: only the experts its live rows chose are evaluated, by the
    four ranks of a chip together. The drafter gives ``x_shard`` and evaluates its two whole experts a rank."""
    prg = nl.program_id(0)
    if chip is not None:
        T_shard, H, dtype = 2, x_tile.shape[0] * x_tile.shape[2], x_tile.dtype
    else:
        (T_shard, H), dtype = x_shard.shape, x_shard.dtype
    E = router_weights.shape[-1]
    T_ep = T_shard * ep_size
    kernel_assert(nl.num_programs(axes=0) == 2, f"{_ERROR_PREFIX} requires LNC=2")
    if chip is not None:
        kernel_assert(tuple(routed_gate_up_weights.shape) == _fp4.GATE_UP_SHAPE
                      and tuple(routed_down_weights.shape) == _fp4.DOWN_SHAPE and (H, T_ep) == (_chip.H, _P_MAX),
                      f"{_ERROR_PREFIX} chip experts: shapes")
    else:
        E_L, _, _, I = routed_gate_up_weights.shape
        _validate(T_shard, H, E, E_L, I, shared_gate_up_weights.shape[-1], ep_size, tp_size, top_k, ep_replica_group,
                  tp_replica_group, x_shard, router_weights, router_bias, routed_gate_up_weights,
                  routed_gate_up_weights_scale, routed_down_weights, routed_down_weights_scale, shared_gate_up_weights,
                  shared_gate_up_weights_scale, shared_down_weights, shared_down_weights_scale)
    Hh = H // 2
    n_k_half = H // _P_MAX // 2

    # this program's half of the router weights, loaded ahead of the norm. Element j of partition p is column
    # p H / 128 + j of a spread row (x_tile), column p + 128 j of the drafter's
    rw_half = nl.ndarray((_P_MAX, n_k_half, E), dtype=nl.bfloat16, buffer=nl.sbuf)
    if chip is not None:
        pattern, offset = [[2 * n_k_half * E, _P_MAX], [E, n_k_half], [1, E]], prg * n_k_half * E
    else:
        pattern, offset = [[E, _P_MAX], [_P_MAX * E, n_k_half], [1, E]], prg * Hh * E
    nisa.dma_copy(dst=rw_half, src=router_weights.ap(pattern=pattern, offset=offset), dge_mode=nisa.dge_mode.none)

    expert_index_shared = nl.ndarray((T_shard, top_k), dtype=nl.int32, buffer=nl.shared_hbm,
                                     name=unique_name("expert_index_shared"))
    W = Hh + 4 + E  # packed dispatch row, bf16 words: [fp8 row (H bytes) | 2 fp32 lane scales | E bf16 affinities]
    packed_shared = nl.ndarray((T_shard, W), dtype=dtype, buffer=nl.shared_hbm, name=unique_name("packed_rows_fp8"))

    if chip is not None:
        x_t = _spread_front(x_tile, gamma, packed_shared, T_shard, H, W, eps)
    else:
        # both programs norm the full rows
        x_sb = _assemble_full_input_lnc2(x_shard, T_shard, H)
        rmsnorm_inplace(x_sb[0:_P_MAX, 0:H], load_gamma_broadcast(gamma, T_shard), T_shard, eps)
        if prg == 0:  # lane 0's quantization runs on the Vector engine while the router runs on the PE
            _quant_lane_to_packed(x_sb[0:T_shard, 0:Hh], packed_shared, 0, T_shard, H, W, dtype)
        x_t = transpose_into_k_tiles(x_sb[0:T_shard, prg * Hh:(prg + 1) * Hh], T_shard)
    part = _router_partial_logits(rw_half, T_shard, E, n_k_half, x_t)
    peer = nl.ndarray((T_shard, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.sendrecv(src=part, dst=peer, send_to_rank=1 - prg, recv_from_rank=1 - prg, pipe_id=_ROUTER_SPLIT_PIPE_ID)
    if prg == 1 and chip is None:
        _quant_lane_to_packed(x_sb[0:T_shard, Hh:H], packed_shared, 1, T_shard, H, W, dtype)
    if prg == 0:
        logits = nl.ndarray((T_shard, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=logits, data1=part, data2=peer, op=nl.add)
        scores = nl.ndarray((T_shard, E), dtype=nl.float32, buffer=nl.sbuf)
        _sqrt_softplus(scores, logits, T_shard, E)
        aff_sb = _route_program0(scores, router_bias, expert_index_shared, T_shard, E, top_k, routed_scaling_factor)
        nisa.dma_copy(dst=packed_shared[0:T_shard, Hh + 4 : W], src=aff_sb[0:T_shard, 0:E])
    nisa.core_barrier(data=expert_index_shared, cores=_LNC_CORES)

    # the first gate / up tiles of the expert that runs first (target: the shared one, it needs no selection) stream
    # while the dispatch collective runs
    pf_tiles = _prefetch_first_expert(shared_gate_up_weights if chip is not None else routed_gate_up_weights, H,
                                      _PREFETCH_CHUNKS)
    nisa.core_barrier(data=packed_shared, cores=_LNC_CORES)

    # EP dispatch
    packed_ep = _all_gather_shared_lnc2(packed_shared, T_ep, ep_replica_group, "packed_ep")

    def shared_expert():
        return _row_moe_tkg_lnc2(hidden_sb, shared_gate_up_weights, shared_gate_up_weights_scale,
                                 shared_down_weights, shared_down_weights_scale,
                                 _tp_group_row_mask_lnc2(rank_id, tp_size, T_shard, T_ep),
                                 nl.ndarray((T_ep, 1), dtype=nl.int32, buffer=nl.sbuf), shared_rank_id, swiglu_limit)

    if chip is not None:
        first = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        rank_sb = nl.ndarray((1, 1), dtype=rank_id.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=rank_sb, src=rank_id)
        nisa.tensor_scalar(dst=first, data=rank_sb.view(nl.int32), op0=nl.subtract, operand0=float(chip["q_in_chip"]),
                           op1=nl.multiply, operand1=float(_chip.EXPERTS // 4), engine=nisa.engine.vector)
        chosen = _chip.select(packed_ep, chip["live"], first, column=Hh + 4)
        hidden_sb = _fp8_dispatch_act_pe_lnc2(packed_ep, H, T_ep, dtype)
        _gate_up_proj.arm_prefetch(pf_tiles)
        shared_sb = shared_expert()  # its matmuls run while the first routed weights load
        s_col_sb = _w8a8_mod._cache[id(hidden_sb)][2]
        rows_f8 = nl.ndarray((T_ep, H), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        nisa.dma_copy(dst=rows_f8, src=packed_ep.view(nl.float8_e4m3)[0:T_ep, 0:H])
        routed_sb = _chip.expert_rows(_fp4.input_major(rows_f8, chip["identity"]), s_col_sb, routed_gate_up_weights,
                                      routed_down_weights, chosen, chip["slots"], swiglu_limit, on_expert=expert_hook)
    else:
        affinities_ep = _copy_columns_private(packed_ep, Hh + 4, E, "affinities_ep")
        hidden_sb = _load_hidden_lane_lnc2(packed_ep.view(nl.float8_e4m3)[0:T_ep, 0:H])
        hidden_sb = _fp8_dispatch_act_lnc2(hidden_sb, packed_ep, H, T_ep, dtype)
        _gate_up_proj.arm_prefetch(pf_tiles)
        routed_sb = _with_scale_broadcast(lambda: _row_moe_tkg_lnc2(
            hidden_sb, routed_gate_up_weights, routed_gate_up_weights_scale, routed_down_weights,
            routed_down_weights_scale, affinities_ep, expert_index_shared, rank_id, swiglu_limit,
            on_expert=None if expert_hook is None else lambda e: expert_hook(), gate_up_rings=1))
        shared_sb = shared_expert()
    nisa.tensor_tensor(dst=routed_sb, data1=routed_sb, data2=shared_sb, op=nl.add)

    # EP combine: each program writes its own half of the partial, then one ReduceScatter
    routed_source = nl.ndarray((T_ep, H), dtype=dtype, buffer=nl.shared_hbm, name=unique_name("moe_partial"))
    nisa.dma_copy(dst=routed_source[0:T_ep, prg * Hh : (prg + 1) * Hh], src=routed_sb)
    nisa.core_barrier(data=routed_source, cores=_LNC_CORES)
    return _reduce_scatter_rows_lnc2(routed_source, T_shard, ep_replica_group, "moe_rs", rs_hook=rs_hook)

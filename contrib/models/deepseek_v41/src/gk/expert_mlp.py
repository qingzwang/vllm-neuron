# SPDX-License-Identifier: Apache-2.0
"""A rank's whole experts on all rows, for the drafter (128 experts, 2 a rank).

    out[t] = sum over e of  a[t, e] * (SiLU(clamp(x_t W_gate_e)) * clamp(x_t W_up_e)) W_down_e

Every expert runs on every row, and the routing weight a[t, e] is 0 where the row did not select it. Each program holds half
of the inputs and makes half of the outputs; the gate/up sums are completed by an exchange. Rows stay on the partitions, so
the result is row-major, as the layer's reduce-scatter takes it.

The gate/up projection of expert e + 1 is emitted before the rest of expert e: the engines work in order and would
otherwise wait for the exchange. Every weight tile has a buffer of its own, so no load waits for the matmul that reads the
previous tile."""

import copy

import nki.isa as nisa
import nki.language as nl

from deepseek_v41_neuron.gk.nk import (
    ActFnType,
    DtypeMode,
    ExpertAffinityScaleMode,
    MLPExpertParameters,
    MLPParameters,
    MLPTKGConstants,
    NormType,
    QuantizationType,
    SbufManager,
    div_ceil,
    get_logger,
    kernel_assert,
    mask_expert_affinities,
    process_down_projection,
    process_gate_up_projection,
    select_expert_params,
)

_ERR = "[DSv4.1 expert MLP]"
_P_MAX = 128
_CALLS = [0]  # one buffer-name prefix a call (the tracer rejects a repeated buffer name)


def _with_full_rings(fn, gate_up_rings: int):
    """Run fn() with one SBUF tile for every weight tile of the gate/up (x gate_up_rings) and down projections
    (auto allocation; the library sizes both rings to two tiles)."""
    C = MLPTKGConstants
    saved = (C.__dict__["calculate_gate_up_tiles"], C.__dict__["calculate_down_tiles"])
    gate_up_orig, down_orig = saved[0].__func__, saved[1].__func__

    def _gate_up(params, dims, sbm, share_memory_scope=False):
        t = gate_up_orig(params, dims, sbm, share_memory_scope)
        if sbm.is_auto_alloc():
            t = type(t)(HTile=t.HTile, num_allocated_w_tile=div_ceil(dims.H_per_shard, t.HTile) * gate_up_rings,
                        last_accessed_addr=t.last_accessed_addr, up_psum_base_bank=t.up_psum_base_bank,
                        I_shard_size=t.I_shard_size)
        return t

    def _down(params, dims, gate_tile_info, sbm):
        t = down_orig(params, dims, gate_tile_info, sbm)
        if sbm.is_auto_alloc():
            t = type(t)(HTile=t.HTile,
                        num_allocated_w_tile=div_ceil(dims.I, dims.I0) * div_ceil(dims.H_per_shard, t.HTile),
                        weight_base_idx=t.weight_base_idx)
        return t

    C.calculate_gate_up_tiles, C.calculate_down_tiles = staticmethod(_gate_up), staticmethod(_down)
    try:
        return fn()
    finally:
        C.calculate_gate_up_tiles, C.calculate_down_tiles = saved


def expert_rows_lnc2(hidden_sb, gate_up, gate_up_scale, down, down_scale, affinities, expert_index, rank_id,
                     swiglu_limit: float, on_expert=None, gate_up_rings: int = 1):
    """This program's row-major ``[T, H / 2]`` bf16 SBUF half of the summed, routing-weighted expert outputs.

    hidden_sb       [128, T, H / 256] SBUF: this program's H half of the rows (H0_T_H1); with the FP8 dispatch a
                    stand-in whose W8A8 activation is registered in w8a8_quant (moe.py)
    gate_up         [E_L, H, 2, I] float8_e4m3 (HBM), gate_up_scale its row-quant scales
    down            [E_L, I, H] float8_e4m3 (HBM), down_scale its row-quant scales
    affinities      [T, E] routing weights of all E experts (this rank's E_L columns start at rank_id * E_L), or
                    [T, E_L] SBUF already this rank's
    swiglu_limit    > 0: gate <= limit and |up| <= limit before SiLU(gate) * up
    on_expert       called with e before expert e's gate/up projection is emitted
    gate_up_rings   gate/up weight ring multiplier (2: gate and up tiles in separate rings)
    """
    E_L = gate_up.shape[0]
    T = hidden_sb.shape[1]
    kernel_assert(hidden_sb.buffer == nl.sbuf and len(hidden_sb.shape) == 3 and hidden_sb.shape[0] == _P_MAX,
                  f"{_ERR} the hidden is this program's [128, T, H1] SBUF half, got {hidden_sb.shape}")
    kernel_assert(32 <= T <= _P_MAX, f"{_ERR} one token tile of 32 .. 128 rows, got {T}")
    kernel_assert(gate_up_scale is not None and down_scale is not None, f"{_ERR} row-quantized weights only")
    if affinities.shape[-1] != E_L:  # all experts' columns: take this rank's E_L (SBUF)
        affinities = mask_expert_affinities(
            expert_affinities=affinities, expert_index=expert_index, rank_id=rank_id, E_L=E_L, T=T,
            K=expert_index.shape[-1], io_dtype=affinities.dtype, mask_unselected_experts=False, output_in_sbuf=True)
    kernel_assert(affinities.buffer == nl.sbuf and tuple(affinities.shape) == (T, E_L),
                  f"{_ERR} local affinities are [T, E_L] in SBUF, got {affinities.shape}")
    limit = swiglu_limit if swiglu_limit > 0 else None
    params = MLPParameters(
        hidden_tensor=hidden_sb,
        gate_proj_weights_tensor=gate_up,
        up_proj_weights_tensor=gate_up,
        down_proj_weights_tensor=down,
        activation_fn=ActFnType.SiLU,
        normalization_type=NormType.NO_NORM,
        gate_w_scale=gate_up_scale,
        up_w_scale=gate_up_scale,
        down_w_scale=down_scale,
        output_dtype=nl.bfloat16,
        use_tkg_gate_up_proj_column_tiling=True,
        use_tkg_down_proj_column_tiling=True,
        expert_params=MLPExpertParameters(
            expert_affinities=affinities, expert_index=expert_index, expert_affinities_eager=None,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE),
        gate_clamp_upper_limit=limit,
        up_clamp_upper_limit=limit,
        up_clamp_lower_limit=-limit if limit is not None else None,
        quantization_type=QuantizationType.ROW,
        dtype_mode=DtypeMode.NON_OCP,
    )
    io_dtype = hidden_sb.dtype
    dims = MLPTKGConstants.calculate_constants(params)
    kernel_assert(dims.E == E_L and dims.T == T, f"{_ERR} dims {dims.E=} {dims.T=}")
    out = nl.ndarray((T, dims.H_per_shard), dtype=nl.bfloat16, buffer=nl.sbuf)

    sbm = SbufManager(0, 200000, get_logger("dsv41_expert_mlp"), use_auto_alloc=True)
    sbm.open_scope()
    call = _CALLS[0]
    _CALLS[0] += 1
    stacked = (gate_up, down, gate_up_scale, down_scale)
    gu_shape = (dims.I0, div_ceil(dims.I, dims.I0), T)
    staged = E_L > 1  # the expert pipeline

    def _gate_up_then_rest(e, p):
        """Emit expert e's gate/up projection and exchange; return the emitter of the rest of the expert."""
        gate_up_sb = sbm.alloc_stack(gu_shape, dtype=nl.float32, name="gate_up_sbuf", buffer=nl.sbuf)
        rows = sbm.alloc_stack((T, dims.H_per_shard), dtype=io_dtype, name="down_sbuf", buffer=nl.sbuf)
        done = process_gate_up_projection(
            hidden=hidden_sb, output=gate_up_sb, params=p, dims=dims, sbm=sbm, defer_post=staged)
        tiles, finish_gate_up = done if staged else (done, None)

        def _rest():
            if staged:
                finish_gate_up()
            act = sbm.alloc_stack(gu_shape, dtype=io_dtype, name="gate_up_sbuf_with_io_dtype", buffer=nl.sbuf)
            nisa.tensor_copy(dst=act, src=gate_up_sb)
            process_down_projection(hidden=act, output=rows, params=p, dims=dims, gate_tile_info=tiles, sbm=sbm)
            weight = sbm.alloc_stack((T, 1), dtype=nl.float32, name="expert_affinity_column", buffer=nl.sbuf)
            nisa.activation(dst=weight, op=nl.copy, data=affinities[:T, nl.ds(e, 1)])
            nisa.tensor_scalar(data=rows, op0=nl.multiply, operand0=weight, dst=rows)
            if e == 0:
                nisa.tensor_copy(dst=out, src=rows)
            else:
                nisa.tensor_tensor(data1=rows, data2=out, op=nl.add, dst=out)
        return _rest

    def _experts():
        sbm.open_scope()
        if not staged:  # one expert: nothing to overlap
            if on_expert is not None:
                on_expert(0)
            select_expert_params(params, 0, stacked[0], stacked[0], stacked[1], None, None, None, stacked[2],
                                 stacked[2], stacked[3], None, None)
            sbm.set_name_prefix(f"xm{call}_e0_")
            _gate_up_then_rest(0, params)()
            sbm.close_scope()
            return
        pending = None
        for e in range(E_L):
            if on_expert is not None:
                on_expert(e)
            select_expert_params(params, e, stacked[0], stacked[0], stacked[1], None, None, None, stacked[2],
                                 stacked[2], stacked[3], None, None)
            sbm.set_name_prefix(f"xm{call}_e{e}_")
            rest = _gate_up_then_rest(e, copy.copy(params))  # the selection is in place: this expert's copy
            if pending is not None:
                sbm.set_name_prefix(f"xm{call}_e{e - 1}_post_")
                pending()
            pending = rest
        sbm.set_name_prefix(f"xm{call}_e{E_L - 1}_post_")
        pending()
        sbm.close_scope()

    _with_full_rings(_experts, gate_up_rings)
    sbm.set_name_prefix("")
    sbm.close_scope()
    return out

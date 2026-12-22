# SPDX-License-Identifier: Apache-2.0
"""Opt-in W8A16 MLP of the Qwen3.8 model (``QWEN38_FP8_MLP=1``).

The MLP weights (gate, up, down) are stored as FP8 e4m3 with one scale per
output channel, quantized at load from the BF16 checkpoint (no calibration).
Decode is weight-bandwidth bound, and the MLP is about 70% of the weight bytes
of a layer, so FP8 storage nearly halves the MLP time of a decode step.

* Decode: nkilib ``mlp`` TKG with ``QuantizationType.ROW``. It multiplies the
  BF16 activation by the FP8 weights (W8A16).
* Prefill (more than 128 tokens): the weights are dequantized to BF16 and the
  BF16 MLP kernel runs, so prefill is also W8A16 (the dequant is a few percent
  of a 4096-token chunk).

Adapted from the Mistral contrib (``contrib/models/mistral/src/fp8_mlp.py``).
"""

from __future__ import annotations

import functools
import os

import torch

# The most tokens that run the FP8 decode (TKG) kernel; more dequantize to BF16.
FP8_MLP_TKG_MAX_T = 128


def fp8_mlp() -> bool:
    """Return whether the MLP stores FP8 weights (``QWEN38_FP8_MLP=1``).

    Example:
        >>> fp8_mlp()  # doctest: +SKIP
        False
    """
    return os.environ.get("QWEN38_FP8_MLP") == "1"


def quantize_per_output_channel(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a ``[K, N]`` weight per output channel (column) to FP8.

    Returns ``(q, scale)``: ``q`` float8_e4m3fn ``[K, N]`` and ``scale`` fp32
    ``[128, N]`` (one row per partition, the layout the nkilib kernel reads),
    with ``w ~= q * scale[0]``.

    Example:
        >>> q, scale = quantize_per_output_channel(torch.randn(8, 4))
        >>> tuple(q.shape), tuple(scale.shape)
        ((8, 4), (128, 4))
    """
    from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX

    wf = w.to(torch.float32)
    scale = (wf.abs().amax(dim=0, keepdim=True) / FP8_CLAMP_MAX).clamp(min=1e-12)
    q = (wf / scale).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX).to(torch.float8_e4m3fn)
    return q, scale.expand(128, scale.shape[1]).contiguous()


def dequantize(w: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Return ``w * scale[0]`` in ``dtype``.

    Example:
        >>> q, s = quantize_per_output_channel(torch.ones(2, 3))
        >>> dequantize(q, s, torch.float32).shape
        torch.Size([2, 3])
    """
    return (w.to(torch.float32) * scale[0:1].to(torch.float32)).to(dtype)


def fp8_loader(loader, part: str):
    """Wrap a BF16 ``[K, N]`` weight loader to return the FP8 weight (``"weight"``) or its scale.

    Example:
        >>> from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader
        >>> fp8_loader(SafetensorsWeightLoader(), "scale")  # doctest: +SKIP
    """
    from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader

    base = loader.transform or (lambda slices, rank: slices[0][:])

    def transform(slices, rank):
        q, scale = quantize_per_output_channel(base(slices, rank))
        return q if part == "weight" else scale

    return SafetensorsWeightLoader(transform=transform)


# trn2 runs float8_e4m3fn as the legacy e4m3 (UNSAFE_FP8FNCAST): its max is 240.
ACT_FP8_MAX = 240.0


def row_quantize_packed(x: torch.Tensor) -> torch.Tensor:
    """``[T, H]`` -> ``[T, H + 4]`` FP8: ``x / s`` per row, then the fp32 dequant scale
    ``s = absmax / 240`` in the last 4 bytes (the nkilib MLP CTE ROW input format, as
    nkilib ``rmsnorm_quant`` writes it).

    Example:
        >>> row_quantize_packed(torch.randn(4, 8)).shape
        torch.Size([4, 12])
    """
    xf = x.float()
    scale = (xf.abs().amax(dim=-1, keepdim=True) / ACT_FP8_MAX).clamp(min=1e-6)
    q = (xf / scale).clamp(-ACT_FP8_MAX, ACT_FP8_MAX).to(torch.float8_e4m3fn)
    tail = scale.contiguous().view(torch.uint8).view(torch.float8_e4m3fn)
    return torch.cat([q, tail], dim=-1)


@functools.lru_cache(maxsize=None)
def _wrapped_nkilib_mlp(lnc: int):
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    from nkilib.core.mlp.mlp import mlp as nkilib_mlp

    return wrap_nki(nkilib_mlp)[lnc]


def fp8_row_mlp(x, weights, scales, *, is_prefill: bool, output_dtype: torch.dtype):
    """W8A16 MLP of the normalized ``[T, H]`` activation. Returns ``[T, H]`` in ``output_dtype``."""
    import vllm_neuron.functional as NF
    from nkilib.core.utils.common_types import (
        ActFnType,
        ComputationMode,
        DtypeMode,
        NormType,
        QuantizationType,
    )

    from vllm_neuron.utils.hardware_config import get_logical_nc_config
    from vllm_neuron.utils.neuron_utils import can_run_kernel

    gate_w, up_w, down_w = weights
    gate_s, up_s, down_s = scales
    # Prefill dequantizes to the BF16 MLP (the row-quantized FP8 CTE was slower).
    if not can_run_kernel(x) or (is_prefill and x.shape[0] > FP8_MLP_TKG_MAX_T):
        g, u, d = (dequantize(w, s, x.dtype) for w, s in zip(weights, scales))
        if not can_run_kernel(x):
            gate = torch.nn.functional.silu((x @ g).float())
            return ((gate * (x @ u).float()).to(x.dtype)) @ d
        return NF.mlp(x, g, u, d)
    hidden = x
    if x.shape[0] > FP8_MLP_TKG_MAX_T:  # a large decode bucket: the CTE takes a row-quantized input
        hidden = row_quantize_packed(x)
    out = _wrapped_nkilib_mlp(get_logical_nc_config())(
        hidden_tensor=hidden.unsqueeze(0),
        gate_proj_weights_tensor=gate_w,
        up_proj_weights_tensor=up_w,
        down_proj_weights_tensor=down_w,
        normalization_weights_tensor=None,
        activation_fn=ActFnType.SiLU,
        normalization_type=NormType.NO_NORM,
        quantization_type=QuantizationType.ROW,
        gate_w_scale=gate_s,
        up_w_scale=up_s,
        down_w_scale=down_s,
        output_dtype=str(output_dtype).removeprefix("torch."),
        store_output_in_sbuf=False,
        eps=1e-6,
        use_tkg_gate_up_proj_column_tiling=True,
        use_tkg_down_proj_column_tiling=True,
        use_tkg_down_proj_optimized_layout=False,
        mode=ComputationMode.PREFILL if x.shape[0] > FP8_MLP_TKG_MAX_T else ComputationMode.DECODE,
        force_cte_mode=x.shape[0] > FP8_MLP_TKG_MAX_T,
        dtype_mode=DtypeMode.AUTO,
    )
    if isinstance(out, (tuple, list)):
        out = out[0]
    return out.squeeze(0)

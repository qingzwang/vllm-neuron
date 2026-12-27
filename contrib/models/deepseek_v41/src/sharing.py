# SPDX-License-Identifier: Apache-2.0
"""What the prefill takes from the decode engine's device tensors instead of loading a second copy, and the FP8 form of
the weights it keeps for itself. Two full copies do not fit in a core's 24 GiB."""

from __future__ import annotations

import numpy as np
import torch


def layer(core, index: int) -> dict:
    """The decode's tensors of a layer: experts (FP4 records), router, and the FP8 output side of the attention."""
    r = core.resident
    out = {
        "moe_gu": r["rgu_w_all"][index],
        "moe_dn": r["rd_w_all"][index],
        "gate_w": r["router_w_all"][index],
        "gate_b": r["router_b_all"][index].reshape(-1),
    }
    for name in ("wq_b", "wo_a", "wo_b"):
        out[f"{name}_q"], out[f"{name}_s"] = r[name][index], r[f"{name}_s"][index]
    return out


def engram(core) -> list:
    """The Engram tables and hash constants, in the order of the kernels' arguments."""
    names = ("limb0", "limb1", "cc", "pc", "oc", "ic", "sfirst", "sheld", "wt0", "st0", "wt1", "st1")
    return [core.resident[f"eng_{name}"] for name in names]


def _columns(w: torch.Tensor) -> tuple:
    """bf16 [K, N] -> E4M3 codes [K, N] as bytes and a power-of-two scale a column [1, N]."""
    import ml_dtypes

    codes = np.empty(tuple(w.shape), np.uint8)
    scales = np.empty((1, w.shape[1]), np.float32)
    for first in range(0, w.shape[1], 2048):  # bounds the fp32 copies of 64 processes
        part = w[:, first : first + 2048].float().numpy()
        largest = np.abs(part).max(0)
        scale = np.exp2(np.ceil(np.log2(np.maximum(largest, 1e-30) / 240.0))).astype(np.float32)
        scale[largest == 0] = 1.0
        codes[:, first : first + 2048] = (part / scale).astype(ml_dtypes.float8_e4m3).view(np.uint8)
        scales[0, first : first + 2048] = scale
    return torch.from_numpy(codes), torch.from_numpy(scales)


def _halves(codes: torch.Tensor, scales: torch.Tensor) -> tuple:
    """Codes [K, N] and scales [1, N] in the layout of the decode's attention weights, a half of the columns a program:
    [2, 128, K / 128, N / 2] and [2, N / 2]. Zeros after K if it is no multiple of 128."""
    K, N = codes.shape
    codes = torch.cat([codes, codes.new_zeros(-K % 128, N)])
    return codes.reshape(-1, 128, 2, N // 2).permute(2, 1, 0, 3).contiguous(), scales.reshape(2, N // 2)


def fp8(W: dict) -> dict:
    """The large bf16 weights of a layer as FP8 columns: ``name`` -> ``name_q``, ``name_s``."""
    out = dict(W)
    for name in ("sh_w1", "sh_w3", "sh_w2", "wq_a", "wkv", "eg_wkv"):
        if name in out:
            out[f"{name}_q"], out[f"{name}_s"] = _halves(*_columns(out.pop(name)))
    return out

# SPDX-License-Identifier: Apache-2.0
"""Row-local operations of the prefill in torch: norm, rotary embedding, the mix of the residual streams."""

from __future__ import annotations

import math

import torch

EPS = 1e-20  # of the norms
HC_EPS = 1e-6
HC = 4  # residual streams


def rms_norm(x, w):
    y = x.float()
    y = w * (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + EPS))
    return y.to(torch.bfloat16)


def _angles(dim: int, positions: int, original: int, base: float, factor: float, fast: float, slow: float):
    """(cos, sin) fp32 [positions, dim / 2], with YaRN's scaled frequencies if ``original`` > 0."""
    f = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original > 0:

        def dimension(rotations):
            return dim * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low, high = max(math.floor(dimension(fast)), 0), min(math.ceil(dimension(slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        f = f / factor * (1 - smooth) + f * smooth
    angle = torch.outer(torch.arange(positions), f)
    unit = torch.polar(torch.ones_like(angle), angle)
    return unit.real.contiguous(), unit.imag.contiguous()


def rope_tables(cfg: dict, positions: int) -> dict:
    """"base": layers without compressed context, "comp": the others."""
    dim, factor, fast, slow = cfg["rope_head_dim"], cfg["rope_factor"], cfg["beta_fast"], cfg["beta_slow"]
    return {
        "base": _angles(dim, positions, 0, cfg["rope_theta"], factor, fast, slow),
        "comp": _angles(dim, positions, cfg["original_seq_len"], cfg["compress_rope_theta"], factor, fast, slow),
    }


def rope(x, cos, sin):
    """Rotates the last 2 * cos.shape[1] columns of bf16 x [R, D], in pairs. As x * C + swapped(x) * S over all columns:
    slices and concatenations of x would compile to copies."""
    D, turned, rows = x.shape[1], 2 * cos.shape[1], cos.shape[0]
    index = torch.arange(D, device=x.device)
    swap = (index[:, None] == torch.bitwise_xor(index[None], 1)).to(torch.bfloat16)
    sign = (torch.arange(turned, device=x.device) % 2).float() * 2.0 - 1.0
    fixed = torch.ones(rows, D - turned, dtype=torch.float32, device=x.device)
    C = torch.cat([fixed, cos.repeat_interleave(2, -1)], -1)
    S = torch.cat([torch.zeros_like(fixed), sin.repeat_interleave(2, -1) * sign], -1)
    return (x.float() * C + (x @ swap).float() * S).to(torch.bfloat16)


def hc_pre(h, mix):
    """A sublayer's input [R, D] from the residual streams [R, 4, D]."""
    return (mix.unsqueeze(-1) * h.float()).sum(1).to(torch.bfloat16)

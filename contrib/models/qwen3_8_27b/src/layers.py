# SPDX-License-Identifier: Apache-2.0
"""Torch building blocks of the Qwen3.8 text stack.

The functions here have no parallelism. The modules call them on the
per-rank shards. They are also the CPU path of each module.
"""

import torch
import torch.nn.functional as F
from torch import nn


class OffsetRMSNorm(nn.Module):
    """RMSNorm with the ``(1 + weight)`` scale. Compute in fp32."""

    def __init__(self, dim: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.float()
        out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + self.eps)
        out = out * (1.0 + self.weight.float())
        return out.to(x.dtype)


def gated_rms_norm(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """GDN output norm: ``weight * rmsnorm(x) * silu(gate)``. No (1 + w) offset."""
    dtype = x.dtype
    out = x.float()
    out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + eps)
    out = weight * out.to(dtype)
    out = out * F.silu(gate.float())
    return out.to(dtype)


def rope_head_ranges(rotary_dim: int, head_dim: int) -> list[tuple[int, int]]:
    """Return the checkpoint dim ranges of one q or k head in kernel order.

    The checkpoint rotates the dim pairs (i, i + rotary_dim / 2) of the first
    ``rotary_dim`` dims. The fused RoPE of the qkv kernel and of the decode
    attention kernel rotates the pairs (i, i + head_dim / 2). The kernel order
    puts the two halves of the rotated dims at the start of each kernel half;
    the pass dims fill the rest of each half. q and k use the same order, so
    q @ k does not change. V keeps its order.

    Example:
        >>> rope_head_ranges(64, 256)
        [(0, 32), (64, 160), (32, 64), (160, 256)]
    """
    r, half = rotary_dim // 2, head_dim // 2
    ranges = [
        (0, r),
        (rotary_dim, rotary_dim + half - r),
        (r, rotary_dim),
        (rotary_dim + half - r, head_dim),
    ]
    return [(a, b) for a, b in ranges if b > a]


def rope_permutation(rotary_dim: int, head_dim: int) -> torch.Tensor:
    """Return the index list that reorders one head into kernel order.

    The index is on the CPU: the weight loaders apply it to checkpoint tensors,
    and the runner builds the model under ``torch.device("meta")``. A meta
    index on a CPU tensor gives uninitialized memory, not an error.
    """
    return torch.cat(
        [torch.arange(a, b, device="cpu") for a, b in rope_head_ranges(rotary_dim, head_dim)]
    )


def rope_cos_sin(
    positions: torch.Tensor,
    rotary_dim: int,
    theta: float,
    dtype: torch.dtype,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cos and sin [T, head_dim] in the kernel order of the head dims.

    Kernel dim p uses the frequency of checkpoint dim p % (head_dim / 2). A
    pass dim gets cos 1 and sin 0, so that the half-split RoPE of the kernels
    leaves it unchanged. For text input the interleaved MRoPE of the
    checkpoint uses the same position on each axis, which equals 1-D RoPE.
    """
    r, half = rotary_dim // 2, head_dim // 2
    dims = torch.arange(head_dim, dtype=torch.int64, device=positions.device)
    freq_index = dims % half
    exponent = (2 * freq_index).float().div(rotary_dim)
    inv_freq = 1.0 / (theta**exponent)
    freqs = positions.float().unsqueeze(-1) * inv_freq.unsqueeze(0)
    is_rot = (freq_index < r).unsqueeze(0)
    cos = torch.where(is_rot, freqs.cos(), torch.ones_like(freqs))
    sin = torch.where(is_rot, freqs.sin(), torch.zeros_like(freqs))
    return cos.to(dtype), sin.to(dtype)


def apply_half_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Half-split RoPE of ``x`` [T, heads, D] with cos/sin [T, D] (kernel order)."""
    half = x.shape[-1] // 2
    xf = x.float()
    rotated = torch.cat((-xf[..., half:], xf[..., :half]), dim=-1)
    out = xf * cos.float().unsqueeze(1) + rotated * sin.float().unsqueeze(1)
    return out.to(x.dtype)


def stable_softplus(x: torch.Tensor) -> torch.Tensor:
    """softplus(x) = max(x, 0) + log1p(exp(-|x|)), without overflow."""
    return torch.clamp(x, min=0.0) + torch.log1p(torch.exp(-x.abs()))


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)

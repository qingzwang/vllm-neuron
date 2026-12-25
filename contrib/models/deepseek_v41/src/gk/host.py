# SPDX-License-Identifier: Apache-2.0
"""A slot's positional inputs of a step."""

import functools
import math

import numpy as np
import torch

from .. import checkpoint

ROWS = 8
WINDOW_SLOTS = 136  # the window cache is a ring of 128 positions and 8 more for the rows of the step
OOB = 1 << 30  # a cache slot that is not written
MASKED = -1.0e30


@functools.lru_cache(maxsize=2)
def _frequencies(compressed: bool) -> torch.Tensor:
    """The reference's rotation frequencies, scaled (YaRN) for the compressed keys."""
    cfg, dim = checkpoint.config(), 64
    base = cfg["compress_rope_theta"] if compressed else cfg["rope_theta"]
    out = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if compressed:

        def dimension(rotations):
            return dim * math.log(cfg["original_seq_len"] / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(dimension(cfg["beta_fast"])), 0)
        high = min(math.ceil(dimension(cfg["beta_slow"])), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        out = out / cfg["rope_factor"] * (1 - smooth) + out * smooth
    return out


def rope_rows(positions: np.ndarray, compressed: bool) -> tuple[np.ndarray, np.ndarray]:
    """fp32 cos and sin [positions, 32], computed as the reference does."""
    angle = torch.outer(torch.as_tensor(positions, dtype=torch.float32), _frequencies(compressed))
    z = torch.polar(torch.ones_like(angle), angle)
    return z.real.numpy(), z.imag.numpy()


def slot_step(first: int) -> dict:
    """The target's positional inputs for a slot whose rows are at ``first`` .. ``first`` + 7."""
    p = np.arange(first, first + ROWS)
    out = {}
    out["cos_c"], out["sin_c"] = rope_rows(p, True)
    out["cos_s"], out["sin_s"] = rope_rows(p, False)
    out["cos_g2"], out["sin_g2"] = rope_rows(np.maximum(p - 1, 0), True)  # a key of two positions has the first's
    held = p[-1] - (p[-1] - np.arange(WINDOW_SLOTS)) % WINDOW_SLOTS  # the position in each ring slot after the writes
    visible = (held <= p[:, None]) & (held >= p[:, None] - 127) & (held >= 0)
    out["win_mask"] = np.where(visible, 0.0, MASKED).astype(np.float32)
    for name, slot in (("win_slot", p % WINDOW_SLOTS), ("comp_slot_r1", p), ("comp_slot_r2", np.where(p % 2, p // 2, OOB))):
        out[name] = slot.astype(np.int32).reshape(ROWS, 1)
    for name, x in (("lens_r1", p + 1), ("lens_r2", (p + 1) // 2), ("last_blk", p // 8)):  # keys to choose from
        out[name] = x.astype(np.float32).reshape(ROWS, 1)
    return out

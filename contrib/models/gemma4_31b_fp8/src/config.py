# SPDX-License-Identifier: Apache-2.0
"""Dimensions of the Gemma 4 31B text decoder and their split over the ranks of one chip."""

from __future__ import annotations

from dataclasses import dataclass

import torch

RANKS = 8  # one Trainium2 chip, one physical core per rank
PREFILL_ROW_TOKENS = 64
CACHE_BLOCK_TOKENS = 128


@dataclass(frozen=True)
class LayerGeometry:
    head_dim: int
    kv_heads: int  # all ranks
    window: int | None
    rope_theta: float
    rotary_fraction: float

    @property
    def queries_per_kv(self) -> int:
        return 4 // self.kv_heads_per_rank

    @property
    def kv_heads_per_rank(self) -> int:
        return max(1, self.kv_heads // RANKS)

    def rope_table(self, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        """FP32 cos, sin ``[length, head_dim / 2]``; dimensions past the rotary fraction are not rotated."""
        rotated = int(self.rotary_fraction * self.head_dim // 2)
        freq = torch.zeros(self.head_dim // 2, dtype=torch.float64)
        freq[:rotated] = self.rope_theta ** (-torch.arange(0, 2 * rotated, 2, dtype=torch.float64) / self.head_dim)
        angle = torch.arange(length, dtype=torch.float64)[:, None] * freq[None]
        return angle.cos().float(), angle.sin().float()


@dataclass(frozen=True)
class Gemma4Config:
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    layer_types: tuple[str, ...]
    sliding: LayerGeometry
    full: LayerGeometry
    logit_softcap: float

    @classmethod
    def from_hf(cls, hf_config) -> "Gemma4Config":
        t = getattr(hf_config, "text_config", hf_config).to_dict()
        rope, kinds = t["rope_parameters"], t["layer_types"]
        # Newer transformers versions move global_head_dim and num_global_key_value_heads to per-layer overrides.
        full = (t.get("per_layer_config") or {}).get(f"{kinds.index('full_attention'):02d}", {})
        full_dim = full.get("head_dim") or t["global_head_dim"]
        full_kv = full.get("num_key_value_heads") or t["num_global_key_value_heads"]
        expected = (5376, 21504, 32, 256, 16, 512, 4)
        got = (t["hidden_size"], t["intermediate_size"], t["num_attention_heads"], t["head_dim"],
               t["num_key_value_heads"], full_dim, full_kv)  # fmt: skip
        if got != expected:
            raise ValueError(f"only the Gemma 4 31B layout {expected} is implemented, got {got}")
        sliding_rope, full_rope = rope["sliding_attention"], rope["full_attention"]
        cfg = cls(
            hidden_size=t["hidden_size"],
            intermediate_size=t["intermediate_size"],
            vocab_size=t["vocab_size"],
            layer_types=tuple(kinds),
            sliding=LayerGeometry(
                t["head_dim"], t["num_key_value_heads"], t["sliding_window"], sliding_rope["rope_theta"], 1.0
            ),
            full=LayerGeometry(
                full_dim, full_kv, None, full_rope["rope_theta"], full_rope.get("partial_rotary_factor", 1.0)
            ),
            logit_softcap=t["final_logit_softcapping"],
        )
        return cfg

    def geometry(self, layer: int) -> LayerGeometry:
        return self.sliding if self.layer_types[layer] == "sliding_attention" else self.full

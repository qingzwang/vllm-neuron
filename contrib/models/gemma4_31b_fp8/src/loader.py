# SPDX-License-Identifier: Apache-2.0
"""Checkpoint -> pre-tiled FP8 weights of one rank.

The FP8 checkpoint stores float8_e4m3fn weights (range +-448) with one BF16 scale per output channel. Trainium2's FP8
format ends at +-240, so weights are stored halved and scales doubled. Halving is exact except for the subnormal values
(below 2^-6, i.e. below 4e-5 of the largest weight), which lose their last bit.

The scales are missing from ``model.safetensors.index.json``; the tensor list therefore comes from the shard files.
"""

from __future__ import annotations

import glob
import os

import torch
from safetensors import safe_open

from .config import RANKS, Gemma4Config
from .kernels.attention import MAX_SCORE
from .kernels.projections import tile_weight

PREFIX = "model.language_model."
QKV_TILE, MLP_TILE, LM_HEAD_TILE = 512, 384, 512


class Checkpoint:
    def __init__(self, path: str, cache_dir: str | None = None):
        if not os.path.isdir(path):
            from huggingface_hub import snapshot_download

            path = snapshot_download(path, cache_dir=cache_dir, allow_patterns=["*.safetensors", "*.json"])
        self._files = [safe_open(f, "pt") for f in sorted(glob.glob(os.path.join(path, "*.safetensors")))]
        self._where = {name: f for f in self._files for name in f.keys()}
        if f"{PREFIX}layers.0.mlp.down_proj.weight_scale" not in self._where:
            raise ValueError(f"{path} has no FP8 weight scales; use RedHatAI/gemma-4-31B-it-FP8-dynamic")

    def slice(self, name: str):
        return self._where[PREFIX + name].get_slice(PREFIX + name)

    def tensor(self, name: str) -> torch.Tensor:
        return self._where[PREFIX + name].get_tensor(PREFIX + name)


def _halved(w: torch.Tensor) -> torch.Tensor:
    table = (torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float() / 2).to(torch.float8_e4m3fn)
    return table.view(torch.uint8)[w.contiguous().view(torch.uint8).long()].view(torch.float8_e4m3fn)


def _column_parallel(ckpt: Checkpoint, name: str, start: int, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Output columns ``[start, start + size)`` -> weight ``[in, size]`` FP8, scales ``[size]`` FP32."""
    w = ckpt.slice(f"{name}.weight")[start : start + size]
    return _halved(w).t(), 2 * ckpt.tensor(f"{name}.weight_scale")[start : start + size].float().view(-1)


def _row_parallel(ckpt: Checkpoint, name: str, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The rank's input columns -> weight ``[in / RANKS, out]`` FP8, scales ``[out]`` FP32."""
    w = ckpt.slice(f"{name}.weight")
    size = w.get_shape()[1] // RANKS
    return _halved(w[:, rank * size : (rank + 1) * size]).t(), 2 * ckpt.tensor(f"{name}.weight_scale").float().view(-1)


def _tiled(w: torch.Tensor, scale: torch.Tensor, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    return tile_weight(w.contiguous(), width), scale.view(-1, width).contiguous()


def layer_tensors(ckpt: Checkpoint, config: Gemma4Config, layer: int, rank: int) -> dict[str, torch.Tensor]:
    geo, name = config.geometry(layer), f"layers.{layer}."
    attn, mlp = name + "self_attn.", name + "mlp."
    columns = [_column_parallel(ckpt, attn + "q_proj", rank * 4 * geo.head_dim, 4 * geo.head_dim)]
    kv_start = rank * geo.kv_heads // RANKS * geo.head_dim
    columns.append(_column_parallel(ckpt, attn + "k_proj", kv_start, 512))
    if geo.window is not None:  # the global layers use K (before its norm) as V
        columns.append(_column_parallel(ckpt, attn + "v_proj", kv_start, 512))
    out = {}
    w, s = (torch.cat(x, dim=-1) for x in zip(*columns))
    out["w_qkv"], out["s_qkv"] = _tiled(w, s, QKV_TILE)
    out["w_o"], out["s_o"] = _tiled(*_row_parallel(ckpt, attn + "o_proj", rank), MLP_TILE)
    mid = config.intermediate_size // RANKS
    out["w_gate"], out["s_gate"] = _tiled(*_column_parallel(ckpt, mlp + "gate_proj", rank * mid, mid), MLP_TILE)
    out["w_up"], out["s_up"] = _tiled(*_column_parallel(ckpt, mlp + "up_proj", rank * mid, mid), MLP_TILE)
    out["w_down"], out["s_down"] = _tiled(*_row_parallel(ckpt, mlp + "down_proj", rank), MLP_TILE)
    out["q_norm"], out["k_norm"] = ckpt.tensor(attn + "q_norm.weight"), ckpt.tensor(attn + "k_norm.weight")
    bound = geo.head_dim * float(out["q_norm"].abs().max() * out["k_norm"].abs().max())
    if bound > MAX_SCORE:
        raise ValueError(f"layer {layer}: attention scores up to {bound:.0f} could overflow the softmax")
    out["pre_attn"] = ckpt.tensor(name + "input_layernorm.weight")
    out["post_attn"] = ckpt.tensor(name + "post_attention_layernorm.weight")
    out["pre_mlp"] = ckpt.tensor(name + "pre_feedforward_layernorm.weight")
    out["post_mlp"] = ckpt.tensor(name + "post_feedforward_layernorm.weight")
    out["layer_scalar"] = ckpt.tensor(name + "layer_scalar").float()
    return out


def shared_tensors(ckpt: Checkpoint, config: Gemma4Config, rank: int) -> dict[str, torch.Tensor]:
    size = config.vocab_size // RANKS
    embed = ckpt.slice("embed_tokens.weight")[rank * size : (rank + 1) * size].to(torch.bfloat16)
    return {
        "embed": embed.contiguous(),
        "w_lm_head": tile_weight(embed.t().contiguous(), LM_HEAD_TILE),
        "final_norm": ckpt.tensor("norm.weight"),
    }

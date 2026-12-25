# SPDX-License-Identifier: Apache-2.0
"""A rank's tensors for the decode kernels, straight from the checkpoint. Nothing is converted ahead of time.

    routed experts   the checkpoint's FP4 codes, rearranged (fp4.py) and expanded on the device; the drafter's few
                     experts are expanded here, to FP8, which holds them exactly
    shared experts   FP8 with a power-of-two scale an output
    attention        FP8 likewise in the target, bf16 in the drafter and for the small projections
    embedding, head  bf16, a 64th of the vocabulary a rank

Attention is split over a chip's 8 lanes, two a rank. An input k of a projection sits at [k % 128, k // 128]: a matmul
contracts over the partitions. The shared expert is split over all 64 ranks and padded to 128 intermediates."""

from __future__ import annotations

import ml_dtypes
import numpy as np
import torch

from .. import checkpoint as ck
from . import engram_tables, fp4, kvstage, sampling

RANKS, LAYERS, DRAFT_LAYERS, H, I = 64, 40, 3, 5120, 2304
LANE_Q, LANE_KV, LANE_HEADS, LANE_O = 1280 // 8, 512 // 8, 32768 // 8, 8192 // 8  # a lane's part of the projections
KV_SOURCES, INDEX_SOURCES, INDEX_ONLY = (2, 8, 14, 20), (2, 8, 14, 20, 24, 28, 32, 36), (24, 28, 32, 36)
ENGRAM_LAYERS = (1, 14)
VOCAB, SHARD = 129280, 2020
SHARED, SHARED_PADDED = I // RANKS, 128
WINDOW_ROWS = 136
_BF16 = torch.bfloat16


def _fp8(w: torch.Tensor, contracted: tuple) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 -> (E4M3 bytes, fp32 power-of-two scales over the ``contracted`` axes, kept). Exact but for values below the
    subnormals of the scale of their output."""
    largest = w.abs().amax(contracted, keepdim=True)
    scale = torch.where(largest > 0, torch.exp2(torch.ceil(torch.log2(largest.clamp_min(1e-38) / 240.0))), 1.0)
    codes = (w / scale).numpy().astype(ml_dtypes.float8_e4m3).view(np.uint8)  # the device's E4M3: at most 240
    return torch.from_numpy(codes), scale


def _tiles(w: torch.Tensor) -> torch.Tensor:
    """[out, in] -> [128, in / 128, out]."""
    return w.t().reshape(-1, 128, w.shape[0]).transpose(0, 1).contiguous()


def _lanes(name: str, q: int, width: int, contracts_heads: bool = False) -> torch.Tensor:
    """The two lanes of rank ``q`` of a chip, [2, 128, in / 128, out], split by outputs (wo_b: by inputs)."""
    part = slice(2 * q * width, 2 * (q + 1) * width)
    w = ck.linear(name, columns=part) if contracts_heads else ck.linear(name, part)
    return torch.stack([_tiles(x) for x in w.split(width, 1 if contracts_heads else 0)])


def _attention(prefix: str, q: int) -> dict:
    """fp32 projections and sinks of an attention module."""
    query, kv = _lanes(prefix + "wq_a", q, LANE_Q), _lanes(prefix + "wkv", q, LANE_KV)
    return {
        "w1": torch.cat([query, kv], 3),
        "wq_b": _lanes(prefix + "wq_b", q, LANE_HEADS),
        "sinks": ck.fp32(prefix + "attn_sink").view(8, 8)[2 * q : 2 * q + 2],
        "wo_a": _lanes(prefix + "wo_a", q, LANE_O),
        "wo_b": _lanes(prefix + "wo_b", q, LANE_O, contracts_heads=True),
    }


def _norms_and_mixers(prefixes: list, name) -> dict:
    """The tensors that every rank holds whole, stacked over the layers; name(x): the kernel's name for x."""

    def stacked(suffix):
        return torch.stack([ck.fp32(p + suffix) for p in prefixes])

    out = {
        name("attn_norm"): stacked("attn_norm.weight"),
        name("q_norm"): stacked("attn.q_norm.weight"),
        name("kv_norm"): stacked("attn.kv_norm.weight"),
    }
    for part in ("attn", "ffn"):
        out[name(f"hc_{part}_fn")] = stacked(f"hc_{part}_fn")
        scale = stacked(f"hc_{part}_scale").repeat_interleave(torch.tensor([4, 4, 16]), 1)
        out[name(f"hc_{part}_aff")] = torch.stack([scale, stacked(f"hc_{part}_base")], 1)
    return out


def _router_and_shared(prefixes: list, rank: int) -> dict:
    shared = slice(rank * SHARED, (rank + 1) * SHARED)
    layers = []
    for p in prefixes:
        gate_up = torch.zeros(1, H, 2, SHARED_PADDED, dtype=torch.uint8)
        gate_up_scale = torch.ones(1, 2, SHARED_PADDED)
        down = torch.zeros(1, SHARED_PADDED, H, dtype=torch.uint8)
        for k, w in enumerate(("w1", "w3")):
            codes, scale = _fp8(ck.linear(f"{p}ffn.shared_experts.{w}", shared), (1,))
            gate_up[0, :, k, :SHARED], gate_up_scale[0, k, :SHARED] = codes.t(), scale[:, 0]
        codes, scale = _fp8(ck.linear(p + "ffn.shared_experts.w2", columns=shared), (1,))
        down[0, :SHARED] = codes.t()
        layers.append({
            "gamma_all": ck.get(p + "ffn_norm.weight").to(_BF16).view(1, H),
            "router_w_all": ck.get(p + "ffn.gate.weight").t().to(_BF16),
            "router_b_all": ck.fp32(p + "ffn.gate.bias").view(1, -1),
            "sgu_w_all": gate_up,
            "sgu_s_all": gate_up_scale,
            "sd_w_all": down,
            "sd_s_all": scale.view(1, H),
        })
    return {n: torch.stack([x[n] for x in layers]) for n in layers[0]}


def target(rank: int) -> dict:
    q, prefixes = rank % 4, [f"layers.{i}." for i in range(LAYERS)]
    out = _norms_and_mixers(prefixes, lambda n: n) | _router_and_shared(prefixes, rank)
    layers = []
    for p in prefixes:
        one = _attention(p + "attn.", q)
        for n in ("w1", "wq_b", "wo_a", "wo_b"):
            one[n], scale = _fp8(one[n], (1, 2))
            one[f"{n}_s"] = scale[:, 0, 0]
        layers.append(one)
    out |= {n: torch.stack([x.pop(n) for x in layers]) for n in list(layers[0])}

    def compressor(i):
        """The projections beside w1 in the layers that own keys or select: compressor, its gate, the head weights."""
        p, parts = f"layers.{i}.attn.", []
        if i in KV_SOURCES:
            parts.append(_lanes(p + "compressor.wkv", q, LANE_KV))
        if i in KV_SOURCES[:3]:
            parts.append(_lanes(p + "compressor.wgate", q, LANE_KV))
        parts.append(_lanes(p + "indexer.weights_proj", q, 32 // 8))
        return torch.cat(parts, 3)

    def stacked(name, layers, convert=lambda w: w):
        return torch.stack([convert(ck.fp32(f"layers.{i}.{name}")) for i in layers])

    for n, layers in (("w2_r2", KV_SOURCES[:3]), ("w2_r1", KV_SOURCES[3:]), ("w2_ix", INDEX_ONLY)):
        out[n] = torch.stack([compressor(i) for i in layers]).to(_BF16)
    out["comp_norm"] = stacked("attn.compressor.norm.weight", KV_SOURCES)
    out["idx_wk_t"] = stacked("attn.indexer.wk.weight", KV_SOURCES, torch.t).to(_BF16)
    out["idx_k_norm"] = stacked("attn.indexer.k_norm.weight", KV_SOURCES)
    out["idx_wq_b"] = torch.stack([_tiles(ck.linear(f"layers.{i}.attn.indexer.wq_b")) for i in INDEX_SOURCES]).to(_BF16)
    out["eng_wkv"] = torch.stack([_lanes(f"layers.{i}.engram.wkv", q, 25600 // 8) for i in ENGRAM_LAYERS]).to(_BF16)
    out["eng_qkw"] = stacked("engram.q_weight", ENGRAM_LAYERS) * stacked("engram.k_weight", ENGRAM_LAYERS)
    out |= engram_tables.resident(rank)

    gate_up = torch.empty(LAYERS, *fp4.GATE_UP_SHAPE, dtype=torch.uint8)
    down = torch.empty(LAYERS, *fp4.DOWN_SHAPE, dtype=torch.uint8)
    for i, p in enumerate(prefixes):
        for j in range(fp4.EXPERTS):
            fp4.pack_expert(ck.get, f"{p}ffn.experts.{rank // 4 * fp4.EXPERTS + j}.", q, gate_up[i, j], down[i, j])
    out["rgu_w_all"], out["rd_w_all"] = gate_up, down

    columns = slice(rank * SHARD, (rank + 1) * SHARD)
    out["norm_w"] = ck.fp32("norm.weight").view(1, H)
    out["lm_head_t"] = ck.linear("head", columns).t().to(_BF16)
    out["embed_shard"] = ck.linear("embed", columns).to(_BF16)
    hashes, bias = sampling.column_tables(rank, SHARD, VOCAB)
    out["smp_colhash"], out["smp_colbias"] = torch.from_numpy(hashes), torch.from_numpy(bias)
    out["vocab_base"] = torch.tensor([[rank * SHARD]], dtype=torch.int32)
    out["rank_id"] = torch.tensor([[rank]], dtype=torch.uint32)
    out["shared_rank_id"] = torch.zeros(1, 1, dtype=torch.uint32)

    return out


def buffers(context: int, device) -> dict:
    """The caches of a slot of ``context`` positions and the kernels' outputs, zero."""
    half = context // 2
    shapes = {
        "win_cache": (_BF16, LAYERS, WINDOW_ROWS, 512),
        "comp_r2": (_BF16, 3, half + 1, 512),  # and the row that empty selections read
        "comp_r1": (_BF16, context + 1, 512),
        "idxk_r2": (_BF16, 3, half, 128),
        "idxk_r1": (_BF16, context, 128),
        "kv_stage": (torch.uint8, kvstage.stage_window(context)[1]),
        "io_tokens": (torch.uint32, 128, 1),
        "io_state": (torch.float32, 3, 8, 1024),
        "io_main_hidden": (_BF16, 3, 2, H),
        "dwin_cache": (_BF16, DRAFT_LAYERS, WINDOW_ROWS, 512),
        "io_drafts": (torch.float32, 16, 5),
    }
    return {name: torch.zeros(shape, dtype=dtype, device=device) for name, (dtype, *shape) in shapes.items()}


# The drafter kernel's MoE weights, resident under "d" + name: the target's have the same names
DRAFTER_MOE = ("gamma_all", "router_w_all", "router_b_all", "rgu_w_all", "rgu_s_all", "rd_w_all", "rd_s_all", "sgu_w_all",
               "sgu_s_all", "sd_w_all", "sd_s_all")
_DRAFT_EXPERTS = 2  # of 128, a rank


def _whole_expert(prefix: str) -> tuple:
    """(gate/up bytes [H, 2, I], scales [2, I], down bytes [I, H], scales [H]) of an FP4 expert, exact in FP8."""

    def fp8(name):
        packed = ck.get(f"{prefix}{name}.weight").view(torch.uint8).long()
        code = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
        w = torch.stack([code[packed & 15], code[packed >> 4]], 2).flatten(1)
        w *= ck.fp32(f"{prefix}{name}.scale").repeat_interleave(32, 1)
        codes, scale = _fp8(w, (1,))
        back = codes.numpy().view(ml_dtypes.float8_e4m3).astype(np.float32) * scale.numpy()
        if not np.array_equal(back, w.numpy()):
            raise ValueError(f"{prefix}{name} is not exact in FP8")
        return codes.t(), scale[:, 0]

    (gate, gate_scale), (up, up_scale), (down, down_scale) = fp8("w1"), fp8("w3"), fp8("w2")
    return torch.stack([gate, up], 1), torch.stack([gate_scale, up_scale]), down.contiguous(), down_scale


def drafter(rank: int) -> dict:
    q, prefixes = rank % 4, [f"mtp.{j}." for j in range(DRAFT_LAYERS)]
    out = _norms_and_mixers(prefixes, lambda n: f"d_{n}")
    layers = [_attention(p + "attn.", q) for p in prefixes]
    for n in layers[0]:
        w = torch.stack([x[n] for x in layers])
        out[f"d_{n}"] = w if n == "sinks" else w.to(_BF16)
    moe = _router_and_shared(prefixes, rank)
    experts = [[_whole_expert(f"{p}ffn.experts.{rank * _DRAFT_EXPERTS + e}.") for e in range(_DRAFT_EXPERTS)] for p in prefixes]
    for k, n in enumerate(("rgu_w_all", "rgu_s_all", "rd_w_all", "rd_s_all")):
        moe[n] = torch.stack([torch.stack([e[k] for e in layer]) for layer in experts])
    out |= {f"d{n}": w for n, w in moe.items()}
    columns = slice(rank * SHARD, (rank + 1) * SHARD)
    out["main_proj"] = _lanes("mtp.0.main_proj", q, H // 8).to(_BF16)
    out["main_norm_w"] = ck.fp32("mtp.0.main_norm.weight")
    out["d_norm_w"] = ck.fp32("mtp.2.norm.weight").view(1, H)
    out["markov_embed"] = ck.get("mtp.2.markov_head.embed.weight").to(_BF16)
    out["markov_head_t"] = ck.linear("mtp.2.markov_head.head", columns).t().to(_BF16)
    return out

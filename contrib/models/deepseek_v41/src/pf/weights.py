# SPDX-License-Identifier: Apache-2.0
"""The prefill's own weights of a rank, from the checkpoint. The rest it shares with the decode (sharing.py).

Linear weights come transposed [in, out], for x @ W. The model's FP8 blocks become bf16, which holds them exactly. The
shared expert and the draft layers' projection are split over a chip's four ranks, everything else is replicated."""

from __future__ import annotations

import torch

from deepseek_v41_neuron import checkpoint as ck

TP = 4
EXPERTS_A_RANK = 6


def first_expert(rank: int) -> int:
    """The first routed expert of the rank's chip. A chip holds 24, each split over its ranks."""
    return rank // TP * TP * EXPERTS_A_RANK


def _transposed(w: torch.Tensor) -> torch.Tensor:
    return w.t().contiguous().to(torch.bfloat16)


def layer(index: int, t: int) -> dict:
    """Backbone layer ``index`` for the chip's rank ``t``."""
    cfg, p = ck.config(), f"layers.{index}."

    def fp32(name):
        return ck.fp32(p + name)

    def linear(name):
        return _transposed(ck.linear(p + name))

    W = {"attn_norm": fp32("attn_norm.weight"), "ffn_norm": fp32("ffn_norm.weight")}
    for k in ("attn", "ffn"):
        W[f"hc_{k}_fn"] = fp32(f"hc_{k}_fn").t().contiguous()
        W[f"hc_{k}_base"], W[f"hc_{k}_scale"] = fp32(f"hc_{k}_base"), fp32(f"hc_{k}_scale")
    W["wq_a"], W["q_norm"] = linear("attn.wq_a"), fp32("attn.q_norm.weight")
    W["wkv"], W["kv_norm"] = linear("attn.wkv"), fp32("attn.kv_norm.weight")
    W["attn_sink"] = fp32("attn.attn_sink")
    if index in cfg["kv_source_layers"]:
        W["cmp_wkv"], W["cmp_norm"] = linear("attn.compressor.wkv"), fp32("attn.compressor.norm.weight")
        if cfg["compress_ratios"][index] > 1:
            W["cmp_wgate"] = linear("attn.compressor.wgate")
    if index in cfg["index_source_layers"]:
        W["idx_wq_b"], W["idx_wproj"] = linear("attn.indexer.wq_b"), linear("attn.indexer.weights_proj")
        if index in cfg["kv_source_layers"]:
            W["idx_wk"], W["idx_knorm"] = linear("attn.indexer.wk"), fp32("attn.indexer.k_norm.weight")
    part = slice(t * 576, (t + 1) * 576)  # of the shared expert's 2304 intermediates
    for name in ("w1", "w3"):
        W[f"sh_{name}"] = _transposed(ck.linear(p + f"ffn.shared_experts.{name}", part))
    W["sh_w2"] = _transposed(ck.linear(p + "ffn.shared_experts.w2", columns=part))
    if index in cfg["engram_layer_ids"]:
        W["eg_wkv"] = linear("engram.wkv")
        W["eg_qk"] = fp32("engram.q_weight") * fp32("engram.k_weight")
    return W


def draft(t: int) -> dict:
    """The draft layers' window: the projection of the backbone's hidden states (split) and each layer's KV."""
    W = {
        "main_proj": _transposed(ck.linear("mtp.0.main_proj", slice(t * 1280, (t + 1) * 1280))),
        "main_norm": ck.fp32("mtp.0.main_norm.weight"),
    }
    for j in range(3):
        W[f"wkv{j}"] = _transposed(ck.linear(f"mtp.{j}.attn.wkv"))
        W[f"kv_norm{j}"] = ck.fp32(f"mtp.{j}.attn.kv_norm.weight")
    return W

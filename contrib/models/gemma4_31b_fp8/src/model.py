# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 31B text decoder for one Trainium2 chip: FP8 weights, BF16 activations, decode and prefill in one step."""

from __future__ import annotations

import torch
import torch.nn as nn
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from vllm.distributed.parallel_state import get_tp_group

from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.nn.sampler import Sampler

from .config import CACHE_BLOCK_TOKENS, RANKS, Gemma4Config
from .kernels.attention import attention_constants, attention_kernel, cache_operands, first_blocks, mask_operands
from .kernels.projections import lm_head_kernel, mlp_kernel, o_proj_kernel, qkv_kernel
from .loader import Checkpoint, layer_tensors, shared_tensors


ATTENTION_OPERANDS = (
    "table_d", "table_p", "turn_d", "turn_p", "write_d", "write_p", "mask_d", "mask_p",
)  # fmt: skip


def _call(kernel, *args, **kwargs):
    return wrap_nki(kernel)[1](*args, **kwargs)


class DecoderLayer(nn.Module):
    """Attention and MLP. The post-MLP norm of a layer runs in the QKV kernel of the next one (or in the LM head)."""

    def __init__(self, geometry):
        super().__init__()
        self.head_dim = geometry.head_dim
        self.nq = geometry.queries_per_kv
        self.window = geometry.window
        self.cache = None  # [blocks, 128, 1024] FP8

    def forward(self, y, residual, previous, rope, operands, constants, all_reduce):
        first = previous is None
        out = _call(
            qkv_kernel, None if first else y, residual, None if first else previous.post_mlp, self.pre_attn,
            None if first else previous.layer_scalar, self.w_qkv, self.s_qkv, self.q_norm, self.k_norm, *rope,
            head_dim=self.head_dim, k_is_v=self.window is None,
        )  # fmt: skip
        q, kv = out[0], out[1]
        h = residual if first else out[2]
        a, _ = _call(attention_kernel, q, kv, self.cache, *(operands[k] for k in ATTENTION_OPERANDS), constants, nq=self.nq)
        y = all_reduce(_call(o_proj_kernel, a, self.w_o, self.s_o))
        y, h = _call(
            mlp_kernel, y, h, self.post_attn, self.pre_mlp, self.w_gate, self.w_up, self.w_down,
            self.s_gate, self.s_up, self.s_down,
        )  # fmt: skip
        return all_reduce(y), h


class Gemma4Decoder(nn.Module):
    def __init__(self, config: Gemma4Config, max_positions: int, num_layers: int | None = None):
        super().__init__()
        self.config = config
        self.group = get_tp_group()
        if self.group.world_size != RANKS:
            raise ValueError(f"tensor-parallel size must be {RANKS} (one chip), got {self.group.world_size}")
        self.embed_scale = torch.tensor(config.hidden_size**0.5, dtype=torch.bfloat16, device="cpu").item()  # as in HF
        n = num_layers or len(config.layer_types)
        self.layers = nn.ModuleList(DecoderLayer(config.geometry(i)) for i in range(n))
        self.max_positions = max_positions

    def load(self, path: str, device, cache_dir: str | None = None) -> None:
        # The runner builds the module on the meta device, so the constants are made here.
        for kind, geo in (("sliding", self.config.sliding), ("full", self.config.full)):
            for name, value in zip(("cos", "sin"), geo.rope_table(self.max_positions)):
                self.register_buffer(f"{kind}_{name}", value.to(device))
        self.register_buffer("attention_constants", attention_constants().to(device))
        ckpt, rank = Checkpoint(path, cache_dir), self.group.rank_in_group
        self._assign(self, shared_tensors(ckpt, self.config, rank), device)
        for i, layer in enumerate(self.layers):
            self._assign(layer, layer_tensors(ckpt, self.config, i, rank), device)

    @staticmethod
    def _assign(module, tensors, device) -> None:
        for name, value in tensors.items():
            module.register_parameter(name, nn.Parameter(value.to(device), requires_grad=False))

    def _all_reduce(self, x):
        return self.group.all_reduce(x)

    def _embed(self, input_ids, rank):
        """Vocabulary-sharded lookup: ids of other ranks contribute zeros to the all-reduce."""
        size = self.embed.shape[0]
        local = input_ids.to(torch.int32) - rank.to(torch.int32) * size
        mine = (local >= 0) & (local < size)
        rows = torch.index_select(self.embed, 0, torch.where(mine, local, 0))
        return self._all_reduce(torch.where(mine[:, None], rows, 0)) * self.embed_scale

    def forward(self, input_ids, positions, tables, groups, num_decode: int, rank, sampling_positions):
        """Logits ``[S, vocab / 8]`` FP32 of the rows ``sampling_positions``.

        ``input_ids``, ``positions`` [T]: ``num_decode`` decode tokens, then rows of 64 consecutive prefill tokens. Padding
        has position 0.
        ``tables``: per cache group, (block table [rows, NB], position of each row's first block [rows]).
        ``groups``: the cache group of every layer. Layers of different groups may share a buffer, so a layer must use
        the table of its own group.
        """
        positions = positions.to(torch.int32)
        rows = torch.arange(num_decode + (positions.shape[0] - num_decode) // 64, device=positions.device)
        row_of_token = torch.cat([rows[:num_decode], rows[num_decode:].repeat_interleave(64)])
        index = positions.to(torch.int64)
        rope, masks, caches = {}, {}, {}
        for layer, group in zip(self.layers, groups):
            if group in caches:
                continue
            table, base = tables[group]
            relative = positions - base.to(torch.int32).index_select(0, row_of_token)
            caches[group] = cache_operands(table, relative, num_decode, layer.cache.shape[0])
            if layer.window not in masks:
                kind = "full" if layer.window is None else "sliding"
                masks[layer.window] = mask_operands(
                    relative, first_blocks(table, relative, num_decode), num_decode, table.shape[1], layer.window
                )
                rope[layer.window] = [getattr(self, f"{kind}_{f}").index_select(0, index) for f in ("cos", "sin")]
        y, h, previous = None, self._embed(input_ids, rank), None
        for layer, group in zip(self.layers, groups):
            w = layer.window
            y, h = layer(y, h, previous, rope[w], masks[w] | caches[group], self.attention_constants, self._all_reduce)
            previous = layer
        y, h = y.index_select(0, sampling_positions), h.index_select(0, sampling_positions)
        logits = _call(lm_head_kernel, y, h, previous.post_mlp, self.final_norm, previous.layer_scalar, self.w_lm_head)
        cap = self.config.logit_softcap
        return torch.tanh(logits / cap) * cap


class Gemma4ForCausalLM(nn.Module):
    """The decoder behind the interface of the vLLM Neuron runner (V2), with on-device sampling."""

    def __init__(self, config: Gemma4Config, neuron_config, max_positions: int):
        super().__init__()
        self.model = Gemma4Decoder(config, max_positions)
        self.sampler = Sampler(
            neuron_config.on_device_sampling_config, process_group=self.model.group.device_group
        )
        self.return_logits = neuron_config.max_logprobs != 0

    @torch.no_grad()
    def forward(
        self,
        input_ids,
        positions,
        inputs_embeds=None,
        attn_metadata=None,
        sampling_positions=None,
        sampling_params=None,
        spec_decode_metadata=None,
        logit_mask=None,
        rank=None,
    ):
        tables, groups = {}, []
        for i in range(len(self.model.layers)):
            group = attn_metadata[_cache_name(i)]
            groups.append(group["kv_group"])
            if groups[-1] not in tables:
                blocks = group["block_table_tensor"].to(torch.int32).clamp(min=0)  # -1 marks unused columns
                base = group.get("swa_kv_pos_offset")
                tables[groups[-1]] = (blocks, blocks[:, 0] * 0 if base is None else base)
        num_decode = attn_metadata[_cache_name(0)]["mixed_decode_rows"]
        logits = self.model(input_ids, positions, tables, groups, num_decode, rank, sampling_positions)
        tokens = self.sampler(logits, sampling_params, logit_mask=logit_mask, tp_rank=rank)
        return tokens, self.model.group.all_gather(logits, dim=1) if self.return_logits else None

    def get_kv_spec(self) -> KVSpec:
        """Every layer declares 1 head x 256 BF16 for K and for V: the 128 KB per block of the real FP8 layout.

        Layers that share a buffer must declare one layout, and the runner takes the dtype from ``--dtype``. The real
        layout is the one of ``bind_kv_cache``.
        """
        return KVSpec(
            layers=[
                LayerSpec(
                    name=_cache_name(i),
                    num_kv_heads=1,
                    head_size=256,
                    dtype=torch.bfloat16,
                    sliding_window_size=layer.window,
                )
                for i, layer in enumerate(self.model.layers)
            ]
        )

    def bind_kv_cache(self, kv_caches) -> None:
        """View each K/V pair as ``[blocks, 128, K 512 | V 512]`` FP8.

        Layers of different cache groups share a buffer. They get the same tensor object, so that the compiler sees one
        input per buffer.
        """
        shared = {}
        for i, layer in enumerate(self.model.layers):
            k, v = kv_caches[_cache_name(i)]
            if v.storage_offset() != k.storage_offset() + k.numel():
                raise RuntimeError("the K and V caches of a layer must be adjacent")
            key = (k.untyped_storage().data_ptr(), k.storage_offset())
            if key not in shared:
                flat = k.as_strided((2 * k.numel(),), (1,), k.storage_offset())
                shared[key] = flat.view(torch.float8_e4m3fn).view(k.shape[0], CACHE_BLOCK_TOKENS, -1)
            layer.cache = shared[key]

    def load_weights(self, checkpoint_path: str, device, cache_dir: str | None) -> None:
        self.model.load(checkpoint_path, device, cache_dir)


def _cache_name(layer: int) -> str:
    return f"layers.{layer}.self_attn"

# SPDX-License-Identifier: Apache-2.0
"""
Qwen3.8-27B text stack (BF16) on Neuron
=======================================

Hybrid dense decoder of ``Qwen/Qwen3.8-27B`` (``qwen3_5_text``):
  - 48 gated-delta-net layers (``gdn.py``), each with a per-request recurrent
    state in the recurrent cache of Model Runner V2.
  - 16 gated full-attention layers (``attention.py``), head_dim 256.
  - A dense SiLU MLP in each layer and an untied LM head.

Hidden states stay replicated on each TP rank; each token mixer and each MLP
ends with one all-reduce. The vision tower and the MTP head are not loaded.
"""

import logging



import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.functional.recurrent_state import prepare_mamba_state_cache_access
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from .fp8_mlp import fp8_loader, fp8_mlp, fp8_row_mlp
from .kernel_gate import kernel_ok
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from .attention import Qwen38Attention
from .config import FULL_ATTENTION, LINEAR_ATTENTION, Qwen38Config, gdn_recurrent_layer_spec
from .gdn import Qwen38GatedDeltaNet
from .layers import OffsetRMSNorm, rope_cos_sin

logger = logging.getLogger(__name__)

CHECKPOINT_TEXT_PREFIX = "model.language_model"


def validate_tp_size(config: Qwen38Config, tp_size: int) -> None:
    divisible = {
        "num_attention_heads": config.num_attention_heads,
        "linear_num_key_heads": config.linear_num_key_heads,
        "linear_num_value_heads": config.linear_num_value_heads,
        "intermediate_size": config.intermediate_size,
        "vocab_size": config.vocab_size,
    }
    for name, value in divisible.items():
        if value % tp_size:
            raise ValueError(f"{name} ({value}) is not divisible by TP {tp_size}.")
    nkv = config.num_key_value_heads
    if nkv % tp_size and tp_size % nkv:
        raise ValueError(f"num_key_value_heads ({nkv}) and TP {tp_size} do not divide.")




class Qwen38MLP(nn.Module):
    """SiLU MLP: gate/up column-parallel, down row-parallel + all-reduce."""

    def __init__(self, config: Qwen38Config):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.dtype = config.torch_dtype
        hidden = config.hidden_size
        inter = config.intermediate_size // self.world_size
        self.gate_proj_weight = nn.Parameter(torch.empty(hidden, inter, dtype=self.dtype))
        self.up_proj_weight = nn.Parameter(torch.empty(hidden, inter, dtype=self.dtype))
        self.down_proj_weight = nn.Parameter(torch.empty(inter, hidden, dtype=self.dtype))
        column = sharding_weight_loader(
            shard_dim=1, shard_size=inter, num_shards=self.world_size, is_storage_transposed=True
        )
        row = sharding_weight_loader(
            shard_dim=0, shard_size=inter, num_shards=self.world_size, is_storage_transposed=True
        )
        self.fp8 = fp8_mlp()
        loaders = {"gate_proj": column, "up_proj": column, "down_proj": row}
        if not self.fp8:
            for proj, loader in loaders.items():
                set_weight_loader(getattr(self, f"{proj}_weight"), loader)
            return
        # W8A16: FP8 weights with one fp32 scale per output channel, [128, N].
        for proj, loader in loaders.items():
            k, n = getattr(self, f"{proj}_weight").shape
            weight = nn.Parameter(torch.empty(k, n, dtype=torch.float8_e4m3fn), requires_grad=False)
            scale = nn.Parameter(torch.empty(128, n, dtype=torch.float32), requires_grad=False)
            set_weight_loader(weight, fp8_loader(loader, "weight"))
            set_weight_loader(scale, fp8_loader(loader, "scale"))
            setattr(self, f"{proj}_weight", weight)
            setattr(self, f"{proj}_scale", scale)

    def forward(self, x: torch.Tensor, is_prefill: bool = True) -> torch.Tensor:
        x = x.to(self.dtype)
        if self.fp8:
            out = fp8_row_mlp(
                x,
                (self.gate_proj_weight, self.up_proj_weight, self.down_proj_weight),
                (self.gate_proj_scale, self.up_proj_scale, self.down_proj_scale),
                is_prefill=is_prefill,
                output_dtype=self.dtype,
            )
        elif kernel_ok("mlp", x):
            out = NF.mlp(x, self.gate_proj_weight, self.up_proj_weight, self.down_proj_weight)
        else:
            gate = torch.nn.functional.silu((x @ self.gate_proj_weight).float())
            out = ((gate * (x @ self.up_proj_weight).float()).to(self.dtype)) @ self.down_proj_weight
        if self.world_size > 1:
            out = self.tp_group.all_reduce(out)
        return out


class Qwen38DecoderLayer(nn.Module):
    def __init__(self, config: Qwen38Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == LINEAR_ATTENTION:
            self.linear_attn = Qwen38GatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = Qwen38Attention(config, layer_idx)
        self.mlp = Qwen38MLP(config)
        self.input_layernorm = OffsetRMSNorm(config.hidden_size, config.rms_norm_eps, config.torch_dtype)
        self.post_attention_layernorm = OffsetRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

    def forward(self, hidden_states, positions, cos_sin, attn_metadata, valid, is_prefill):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.layer_type == LINEAR_ATTENTION:
            hidden_states = self.linear_attn(hidden_states, attn_metadata, valid, is_prefill)
        else:
            hidden_states = self.self_attn(hidden_states, positions, cos_sin, attn_metadata, is_prefill)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, is_prefill)
        return residual + hidden_states




class Qwen38TextModel(nn.Module):
    def __init__(self, config: Qwen38Config):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            [Qwen38DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = OffsetRMSNorm(config.hidden_size, config.rms_norm_eps, config.torch_dtype)

    def forward(self, input_ids, positions, attn_metadata, valid, is_prefill, rank=None,
                inputs_embeds=None, is_token_ids=None):
        hidden_states = self.embed_tokens(input_ids, scatter_tokens=False, rank=rank)
        hidden_states = NF.merge_prompt_embeds(hidden_states, inputs_embeds, is_token_ids)
        cfg = self.config
        cos_sin = rope_cos_sin(positions, cfg.rotary_dim, cfg.rope_theta, cfg.torch_dtype, cfg.head_dim)
        for layer in self.layers:
            hidden_states = layer(hidden_states, positions, cos_sin, attn_metadata, valid, is_prefill)
        hidden_states = self.norm(hidden_states)
        return hidden_states


class Qwen38ForCausalLM(nn.Module):
    """Qwen3.8 text stack with a column-parallel LM head."""

    def __init__(self, config: Qwen38Config):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        validate_tp_size(config, self.world_size)

        self.model = Qwen38TextModel(config)
        self.attention_layer_ids = [
            i for i, t in enumerate(config.layer_types) if t == FULL_ATTENTION
        ]
        self.metadata_layer_name = f"layers.{self.attention_layer_ids[0]}.self_attn"

        neuron_config = config.neuron_config
        self.on_device_sampling_config = (
            neuron_config.on_device_sampling_config if neuron_config else None
        )
        debug_logits_enabled = (
            neuron_config is not None and neuron_config.debug_logits_dir is not None
        )
        self._gather_logits = (
            neuron_config is not None and neuron_config.max_logprobs != 0
        ) or debug_logits_enabled

        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0, shard_size=config.vocab_size // self.world_size, num_shards=self.world_size
            ),
        )
        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config, process_group=self.tp_group.device_group
            )

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None):
        return cls(Qwen38Config.from_configs(hf_config, neuron_config))

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ):
        if spec_decode_metadata is not None:
            raise ValueError("Speculative decode is not supported for this model.")
        positions = positions.to(torch.int32)
        meta = attn_metadata[self.metadata_layer_name]
        max_query_len = meta["max_query_len"]
        is_prefill = max_query_len > meta["decode_token_threshold"]
        # A real token has a KV slot in a real block (block id >= 1). The
        # runner maps a pad token to the null block 0.
        valid = meta["slot_mapping"] > 0
        hidden_states = self.model(
            input_ids, positions, attn_metadata, valid, is_prefill, rank=rank,
            inputs_embeds=inputs_embeds, is_token_ids=is_token_ids,
        )
        if (
            not is_prefill
            and max_query_len == 1
            and sampling_positions is not None
            and hidden_states.shape[0] == sampling_positions.shape[0]
        ):
            hidden_states_for_logits = hidden_states
        else:
            hidden_states_for_logits = torch.index_select(hidden_states, dim=0, index=sampling_positions)

        logits = self.lm_head(hidden_states_for_logits)
        if self.on_device_sampling_config is None:
            return logits
        sampled_tokens = self.sampler(logits, sampling_params, logit_mask=logit_mask, tp_rank=rank)
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)
        return sampled_tokens, gathered_logits

    # ── KV cache and recurrent state ─────────────────────────────────────

    def get_kv_spec(self) -> KVSpec:
        layers = []
        for layer in self.model.layers:
            if layer.layer_type == FULL_ATTENTION:
                attn = layer.self_attn
                layers.append(
                    LayerSpec(
                        name=attn.layer_name,
                        num_kv_heads=attn.kv_heads_per_rank,
                        head_size=attn.head_dim,
                        dtype=attn.dtype,
                    )
                )
            else:
                layers.append(
                    gdn_recurrent_layer_spec(layer.linear_attn.layer_name, self.config, self.world_size)
                )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        for layer in self.model.layers:
            attention = layer.layer_type == FULL_ATTENTION
            mixer = layer.self_attn if attention else layer.linear_attn
            name = mixer.layer_name
            if name not in kv_caches:
                raise KeyError(f"KV cache for layer {name} is not initialized.")
            views = kv_caches[name]
            if attention:
                mixer.bind_cache(views[0], views[1])
                continue
            for view, shape, dtype in zip(views, mixer.state_shapes, mixer.state_dtypes, strict=True):
                if tuple(view.shape[1:]) != tuple(shape) or view.dtype != dtype:
                    raise ValueError(
                        f"The state view of {name} has the shape {tuple(view.shape[1:])} "
                        f"{view.dtype}. Use {tuple(shape)} {dtype}."
                    )
            bases, layout = prepare_mamba_state_cache_access(views)
            mixer.state_cache_bases = tuple(bases)
            mixer.state_cache_layout = layout
        self._maybe_enable_decode_kernel()

    def _maybe_enable_decode_kernel(self) -> None:
        """Attach the fused GDN decode kernel to each GDN layer when it can run."""
        try:
            from .kernels.gdn_decode import attach_decode_kernel
        except ImportError:
            return
        for layer in self.model.layers:
            if layer.layer_type == LINEAR_ATTENTION:
                attach_decode_kernel(layer.linear_attn)

    # ── Weight loading ───────────────────────────────────────────────────

    def checkpoint_mappings(self) -> dict[str, str | list[str]]:
        src = CHECKPOINT_TEXT_PREFIX
        lm_head = f"{src}.embed_tokens.weight" if self.config.tie_word_embeddings else "lm_head.weight"
        mappings: dict[str, str | list[str]] = {
            "model.embed_tokens.weight": f"{src}.embed_tokens.weight",
            "model.norm.weight": f"{src}.norm.weight",
            "lm_head.weight": lm_head,
        }
        for i, layer in enumerate(self.model.layers):
            dst, ckpt = f"model.layers.{i}", f"{src}.layers.{i}"
            mappings[f"{dst}.input_layernorm.weight"] = f"{ckpt}.input_layernorm.weight"
            mappings[f"{dst}.post_attention_layernorm.weight"] = f"{ckpt}.post_attention_layernorm.weight"
            if layer.layer_type == FULL_ATTENTION:
                a, c = f"{dst}.self_attn", f"{ckpt}.self_attn"
                mappings[f"{a}.qkv_proj_weight"] = [
                    f"{c}.q_proj.weight", f"{c}.k_proj.weight", f"{c}.v_proj.weight"
                ]
                mappings[f"{a}.gate_proj_weight"] = [f"{c}.q_proj.weight"]
                mappings[f"{a}.o_proj_weight"] = f"{c}.o_proj.weight"
                mappings[f"{a}.q_norm.weight"] = f"{c}.q_norm.weight"
                mappings[f"{a}.k_norm.weight"] = f"{c}.k_norm.weight"
            else:
                a, c = f"{dst}.linear_attn", f"{ckpt}.linear_attn"
                mappings[f"{a}.in_proj_weight"] = [
                    f"{c}.in_proj_qkv.weight", f"{c}.in_proj_z.weight",
                    f"{c}.in_proj_b.weight", f"{c}.in_proj_a.weight"
                ]
                mappings[f"{a}.conv1d_weight"] = f"{c}.conv1d.weight"
                mappings[f"{a}.A_log"] = f"{c}.A_log"
                mappings[f"{a}.dt_bias"] = f"{c}.dt_bias"
                mappings[f"{a}.norm_weight"] = f"{c}.norm.weight"
                mappings[f"{a}.out_proj_weight"] = f"{c}.out_proj.weight"
            m, c = f"{dst}.mlp", f"{ckpt}.mlp"
            for proj in ("gate_proj", "up_proj", "down_proj"):
                mappings[f"{m}.{proj}_weight"] = f"{c}.{proj}.weight"
                if layer.mlp.fp8:
                    mappings[f"{m}.{proj}_scale"] = f"{c}.{proj}.weight"
        return mappings

    def load_weights(self, checkpoint_path: str, device: torch.device, cache_dir: str | None) -> None:
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        result = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.checkpoint_mappings(), device
        )
        self.load_state_dict(result.state_dict, strict=False, assign=True)
        missing = [
            name
            for name, param in self.named_parameters()
            if name not in result.state_dict or param.is_meta
        ]
        if missing:
            raise RuntimeError(f"{len(missing)} parameters did not load, e.g. {missing[:4]}.")

    def load_weights_lite(self, checkpoint_path: str, device: torch.device, cache_dir: str | None) -> None:
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        checkpoint._ensure_indexed()

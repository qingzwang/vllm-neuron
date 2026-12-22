# SPDX-License-Identifier: Apache-2.0
"""
Qwen3.8-27B text-stack config
=============================

``Qwen38Config`` is the dataclass that the Neuron model reads. The fields come
from the ``text_config`` (``qwen3_5_text``) of a
``Qwen3_5ForConditionalGeneration`` checkpoint such as ``Qwen/Qwen3.8-27B``.

The text stack is a hybrid dense decoder:
  - Each fourth layer is a gated full-attention layer (head_dim 256, partial
    RoPE on 64 dims, QK-norm, sigmoid output gate). The other layers are
    gated-delta-net (GDN) linear-attention layers with a recurrent state.
  - Each layer has a dense SiLU MLP.
  - Every RMSNorm, except the GDN output norm, scales by ``1 + weight``.

This module imports no Neuron or vLLM module at import time, so that the
plugin entry point and the factory can import it in the front-end process.
"""

import json
import os
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

TEXT_MODEL_TYPE = "qwen3_5_text"
FULL_ATTENTION = "full_attention"
LINEAR_ATTENTION = "linear_attention"

# Names of the two recurrent states of a GDN layer, in page order. The conv
# state (model dtype) comes first, so the delta-rule state starts at an
# offset that is a multiple of 4 bytes.
GDN_STATE_NAMES = ("conv", "ssm")

# The chunk of the gdn_cte prefill kernel. A recurrent state saved on this
# token grid gives the same output as a cold prefill, so it is the prefix
# caching checkpoint alignment.
GDN_CHECKPOINT_ALIGNMENT = 128

# Environment override of the delta-rule state dtype ("float32" or
# "bfloat16"). The checkpoint asks for float32 (``mamba_ssm_dtype``).
SSM_DTYPE_ENV = "QWEN38_SSM_STATE_DTYPE"


@dataclass
class Qwen38Config:
    vocab_size: int = 248320
    hidden_size: int = 5120
    intermediate_size: int = 17408
    num_hidden_layers: int = 64
    layer_types: list[str] = field(default_factory=list)
    full_attention_interval: int = 4

    # Gated full attention
    num_attention_heads: int = 24
    num_key_value_heads: int = 4
    head_dim: int = 256
    attn_output_gate: bool = True
    attention_bias: bool = False
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0
    rope_type: str = "default"
    max_position_embeddings: int = 262144

    # Gated delta net
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 48
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    mamba_ssm_dtype: str = "float32"

    rms_norm_eps: float = 1e-6
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: object | None = None

    def __post_init__(self):
        if not self.layer_types:
            self.layer_types = [
                FULL_ATTENTION
                if (i + 1) % self.full_attention_interval == 0
                else LINEAR_ATTENTION
                for i in range(self.num_hidden_layers)
            ]
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"layer_types has {len(self.layer_types)} entries, but the model "
                f"has {self.num_hidden_layers} layers. Make the two values equal."
            )
        unknown = set(self.layer_types) - {FULL_ATTENTION, LINEAR_ATTENTION}
        if unknown:
            raise ValueError(f"Layer types {sorted(unknown)} are not supported.")
        if FULL_ATTENTION not in self.layer_types:
            raise ValueError(
                "The text stack has no full-attention layer. The model reads the "
                "step metadata from the first full-attention layer."
            )
        if self.hidden_act != "silu":
            raise ValueError(f"hidden_act '{self.hidden_act}' is not supported.")
        if not self.attn_output_gate:
            raise ValueError("attn_output_gate=False is not supported.")
        if self.attention_bias:
            raise ValueError("attention_bias=True is not supported.")
        if self.rope_type != "default":
            raise ValueError(f"rope_type '{self.rope_type}' is not supported.")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError("GDN value heads must be a multiple of the key heads.")

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def ssm_state_dtype(self) -> torch.dtype:
        override = os.environ.get(SSM_DTYPE_ENV)
        dtype = override or self.mamba_ssm_dtype
        if isinstance(dtype, torch.dtype):
            return dtype
        if dtype in (None, "auto"):
            return self.torch_dtype
        return getattr(torch, dtype)

    @classmethod
    def from_configs(cls, hf_config, neuron_config=None) -> "Qwen38Config":
        """Build the text config from an HF config, a config dict or a path."""
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                hf_config = json.load(f)
        if isinstance(hf_config, PretrainedConfig):
            text_config = hf_config.get_text_config()
            config_dict = text_config.to_dict()
            dtype = None
            for source in (text_config, hf_config):
                for attr in ("dtype", "torch_dtype"):
                    dtype = dtype or getattr(source, attr, None)
            outer_tie = getattr(hf_config, "tie_word_embeddings", None)
        else:
            outer = dict(hf_config)
            config_dict = dict(outer.get("text_config", outer))
            dtype = (
                config_dict.get("dtype")
                or config_dict.get("torch_dtype")
                or outer.get("dtype")
                or outer.get("torch_dtype")
            )
            outer_tie = outer.get("tie_word_embeddings")
        if config_dict.get("tie_word_embeddings") is None and outer_tie is not None:
            config_dict["tie_word_embeddings"] = outer_tie
        if dtype is not None:
            config_dict["torch_dtype"] = dtype

        from vllm_neuron.model.config_utils import hoist_rope_parameters

        config_dict = hoist_rope_parameters(config_dict)
        rope_parameters = config_dict.get("rope_parameters") or {}
        for key in ("rope_theta", "partial_rotary_factor", "rope_type"):
            if key in rope_parameters:
                config_dict.setdefault(key, rope_parameters[key])

        field_names = set(cls.__dataclass_fields__)
        filtered = {
            k: v for k, v in config_dict.items() if k in field_names and v is not None
        }
        if isinstance(filtered.get("torch_dtype"), str):
            filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])
        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        return cls(**filtered)


def gdn_state_layout(
    config: Qwen38Config, tp_size: int
) -> tuple[tuple[tuple[int, ...], ...], tuple[torch.dtype, ...]]:
    """Return the per-rank shapes and dtypes of the recurrent state of a GDN layer.

    - ``conv``: ``[conv_dim_per_rank, K - 1]`` in the model dtype.
    - ``ssm``: ``[Dk, Hv_per_rank, Dv]``, the delta-rule state (key row major).

    Example:
        >>> shapes, dtypes = gdn_state_layout(Qwen38Config(), 4)
        >>> shapes
        ((2560, 3), (128, 12, 128))
    """
    key_dim = config.linear_num_key_heads * config.linear_key_head_dim
    value_dim = config.linear_num_value_heads * config.linear_value_head_dim
    conv_dim_per_rank = (2 * key_dim + value_dim) // tp_size
    nv = config.linear_num_value_heads // tp_size
    shapes = (
        (conv_dim_per_rank, config.linear_conv_kernel_dim - 1),
        (config.linear_key_head_dim, nv, config.linear_value_head_dim),
    )
    return shapes, (config.torch_dtype, config.ssm_state_dtype)


def gdn_recurrent_layer_spec(name: str, config: Qwen38Config, tp_size: int):
    """Return the ``RecurrentLayerSpec`` of one GDN layer at ``tp_size``.

    The spec declares one prefill checkpoint on the gdn_cte chunk grid, which
    is what vLLM's ``mamba_cache_mode="align"`` prefix caching needs. The model
    and the factory both build their state declarations here, so the runner
    and the platform see one geometry.
    """
    from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum

    from vllm_neuron.model.kv_cache import RecurrentLayerSpec

    shapes, dtypes = gdn_state_layout(config, tp_size)
    return RecurrentLayerSpec(
        name=name,
        state_shapes=shapes,
        state_dtypes=dtypes,
        state_names=GDN_STATE_NAMES,
        state_backend_type=MambaAttentionBackendEnum.GDN_ATTN,
        state_num_prefill_checkpoint_blocks=1,
        state_prefill_checkpoint_alignment=GDN_CHECKPOINT_ALIGNMENT,
    )

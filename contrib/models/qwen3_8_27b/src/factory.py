# SPDX-License-Identifier: Apache-2.0
"""Factory for Qwen3.8-27B (``Qwen3_5ForConditionalGeneration``, text only).

The factory validates the config, gives vLLM the hybrid-model interface
(``is_hybrid`` and the recurrent state geometry), and builds the text stack.
The vision tower and the MTP head of the checkpoint are not loaded.

This module has no heavy import at module level. The front-end process
imports it to read the recurrent state geometry before the model loads.
"""

from typing import TYPE_CHECKING, ClassVar, Literal

import os
import torch
import torch.nn as nn
from transformers import PretrainedConfig

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def _text_config(hf_config):
    if isinstance(hf_config, dict):
        return hf_config.get("text_config", hf_config)
    get_text_config = getattr(hf_config, "get_text_config", None)
    return get_text_config() if get_text_config is not None else hf_config


def _get(config, key: str, default=None):
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


class Qwen3_5ForConditionalGeneration(nn.Module):
    """Factory that validates the config and builds the Qwen3.8 text stack."""

    # The gated-delta-net layers keep a recurrent state. vLLM reads these
    # flags to build a hybrid cache config, and vLLM Neuron then serves the
    # model on Model Runner V2.
    is_hybrid: ClassVar[Literal[True]] = True
    has_inner_state: ClassVar[Literal[True]] = True
    # The GDN layers save a prefill checkpoint on the gdn_cte chunk grid, so
    # align-mode prefix caching works.
    supports_mamba_prefix_caching: ClassVar[Literal[True]] = True

    def __init__(
        self,
        hf_config: PretrainedConfig,
        neuron_config=None,
        *,
        vllm_config: "VllmConfig | None" = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self._model = self._select_implementation(hf_config, neuron_config)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, *args, **kwargs):
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config=None,
        *,
        text_neuron_config=None,
        encoder_neuron_config=None,
    ) -> nn.Module:
        if encoder_neuron_config is not None:
            raise ValueError(
                "This Qwen3.8 implementation has no vision encoder. Remove the "
                "encoder neuron config and send text-only requests."
            )
        if neuron_config is None:
            neuron_config = text_neuron_config
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(cls, hf_config, neuron_config) -> nn.Module:
        cls._validate_config(hf_config, neuron_config)
        from vllm.config import get_current_vllm_config_or_none

        cls._validate_engine_config(neuron_config, get_current_vllm_config_or_none())

        from .model import Qwen38ForCausalLM

        return Qwen38ForCausalLM.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(cls, hf_config, neuron_config) -> None:
        from .config import TEXT_MODEL_TYPE, Qwen38Config

        text = _text_config(hf_config)
        text_type = _get(text, "model_type")
        if text_type != TEXT_MODEL_TYPE:
            raise ValueError(
                f"The text config has model_type {text_type!r}. This "
                f"implementation supports {TEXT_MODEL_TYPE!r} only."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(f"quantization={quantization!r} is not supported.")
        if _get(hf_config, "quantization_config") or _get(text, "quantization_config"):
            raise ValueError("A quantized checkpoint is not supported.")
        config = Qwen38Config.from_configs(hf_config)
        if config.torch_dtype != torch.bfloat16:
            raise ValueError("This model on Neuron supports bfloat16 only.")

    @classmethod
    def _validate_engine_config(cls, neuron_config, vllm_config) -> None:
        if vllm_config is None:
            return
        if vllm_config.speculative_config is not None:
            raise ValueError("Speculative decoding is not supported for this model yet.")
        model_config = vllm_config.model_config
        if model_config is not None and model_config.dtype != torch.bfloat16:
            raise ValueError("This model on Neuron supports bfloat16 only.")
        cache_config = vllm_config.cache_config
        if cache_config is not None:
            mode = getattr(cache_config, "mamba_cache_mode", "none")
            if mode not in (None, "none", "align"):
                raise ValueError(
                    f"mamba_cache_mode={mode!r} is not supported. Use 'align' "
                    "(prefix caching) or 'none'."
                )
            if cache_config.cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3"):
                raise ValueError("The KV cache must be BF16 or FP8 (e4m3).")
            if str(cache_config.cache_dtype).startswith("fp8") and os.environ.get("QWEN38_KT_LAYOUT", "1") != "1":
                raise ValueError("The FP8 KV cache needs the K^T cache layout (QWEN38_KT_LAYOUT=1).")
        scheduler_config = vllm_config.scheduler_config
        segments = getattr(neuron_config, "kv_segment_size_buckets", None)
        if model_config is not None and scheduler_config is not None and not segments:
            if scheduler_config.max_num_batched_tokens < model_config.max_model_len:
                raise ValueError(
                    "This model prefills each prompt in one step unless segmented "
                    "prefill is on. Set kv_segment_size_buckets in neuron_config, "
                    "or set max_num_batched_tokens to max_model_len."
                )

    # -- vLLM hybrid interface ------------------------------------------------

    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config: "VllmConfig") -> list:
        """Return the per-rank state geometry of each GDN layer."""
        from vllm.v1.kv_cache_interface import MambaSpec

        from .config import LINEAR_ATTENTION, Qwen38Config, gdn_recurrent_layer_spec

        config = Qwen38Config.from_configs(vllm_config.model_config.hf_config)
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        specs = []
        for i, layer_type in enumerate(config.layer_types):
            if layer_type != LINEAR_ATTENTION:
                continue
            layer = gdn_recurrent_layer_spec(f"layers.{i}.linear_attn", config, tp_size)
            specs.append(
                MambaSpec(
                    block_size=-1,
                    shapes=layer.state_shapes,
                    dtypes=layer.state_dtypes,
                    mamba_type=layer.state_backend_type,
                    num_prefill_checkpoint_blocks=layer.state_num_prefill_checkpoint_blocks,
                    prefill_checkpoint_alignment=layer.state_prefill_checkpoint_alignment,
                    num_heads=layer.state_num_heads,
                    tokens_per_state=layer.state_tokens_per_state,
                    tp_replicated=layer.state_tp_replicated,
                )
            )
        return specs

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: "VllmConfig"):
        return cls.get_mamba_specs_from_config(vllm_config)[0].shapes

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: "VllmConfig"):
        return cls.get_mamba_specs_from_config(vllm_config)[0].dtypes

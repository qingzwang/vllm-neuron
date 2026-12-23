# SPDX-License-Identifier: Apache-2.0
"""vLLM ModelRegistry entry of the FP8 Gemma 4 31B text decoder."""

from __future__ import annotations

import torch.nn as nn


class Gemma4FP8ForConditionalGeneration(nn.Module):
    """Checks the configuration and builds the decoder.

    vLLM inspects the registered class before any worker exists, and requires the methods below ``from_configs``. The
    Neuron runner only calls ``from_configs``.
    """

    is_text_generation_model = True
    supports_mixed_batch = True
    loads_quantized_weights = True

    @classmethod
    def from_configs(cls, hf_config, neuron_config=None, *, text_neuron_config=None, encoder_neuron_config=None):
        from vllm.config import get_current_vllm_config

        from .config import CACHE_BLOCK_TOKENS, Gemma4Config
        from .model import Gemma4ForCausalLM

        neuron_config = neuron_config or text_neuron_config
        vllm_config = get_current_vllm_config()
        block_size = vllm_config.cache_config.block_size
        if block_size != CACHE_BLOCK_TOKENS:
            raise ValueError(f"start the server with --block-size {CACHE_BLOCK_TOKENS} (got {block_size})")
        raw = (vllm_config.additional_config or {}).get("neuron_config") or {}
        if not raw.get("mixed_prefill_rows"):
            raise ValueError("this model runs mixed batches only: set neuron_config.mixed_prefill_rows, e.g. [1, 2, 4]")
        if any(b % 32 for b in raw.get("num_seqs_buckets") or [1]):
            raise ValueError("num_seqs_buckets must be set to multiples of 32")
        if neuron_config is None or neuron_config.on_device_sampling_config is None:
            raise ValueError("this model needs on-device sampling (neuron_config.on_device_sampling_config)")
        return Gemma4ForCausalLM(
            Gemma4Config.from_hf(hf_config), neuron_config, max_positions=vllm_config.model_config.max_model_len
        )

    def __init__(self, *, vllm_config=None, prefix: str = "") -> None:
        super().__init__()
        raise NotImplementedError("use from_configs")

    def embed_input_ids(self, input_ids):
        raise NotImplementedError

    def forward(self, input_ids, positions, *args, **kwargs):
        raise NotImplementedError

    def compute_logits(self, hidden_states):
        raise NotImplementedError

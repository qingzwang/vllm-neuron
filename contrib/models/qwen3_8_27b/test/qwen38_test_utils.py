# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for the Qwen3.8-27B contrib tests.

- The pinned ``config.json`` text config of ``Qwen/Qwen3.8-27B``.
- The HF reference of the text stack: transformers ``Qwen3_5ForCausalLM``
  (``qwen3_5_text``), loaded from the ``model.language_model.`` prefix.
- A random-weight tiny checkpoint in the layout of the real one: outer
  ``qwen3_5`` config, an untied ``lm_head.weight``, a vision tensor and an MTP
  tensor that the loader must skip, GDN with 3 value heads per key head, and
  the head_dim 256 partial-RoPE gated attention.
"""

import copy
import json
import os

import torch

MODEL_ID = "Qwen/Qwen3.8-27B"
HF_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
ARCHITECTURE = "Qwen3_5ForConditionalGeneration"
TEXT_PREFIX = "model.language_model."

_LAYER_TYPES = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(64)]
PINNED_TEXT_CONFIG = {
    "attention_bias": False,
    "attention_dropout": 0.0,
    "attn_output_gate": True,
    "full_attention_interval": 4,
    "head_dim": 256,
    "hidden_act": "silu",
    "hidden_size": 5120,
    "initializer_range": 0.02,
    "intermediate_size": 17408,
    "layer_types": _LAYER_TYPES,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 48,
    "linear_value_head_dim": 128,
    "mamba_ssm_dtype": "float32",
    "max_position_embeddings": 262144,
    "mtp_num_hidden_layers": 1,
    "mtp_use_dedicated_embeddings": False,
    "num_attention_heads": 24,
    "num_hidden_layers": 64,
    "num_key_value_heads": 4,
    "partial_rotary_factor": 0.25,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    },
    "tie_word_embeddings": False,
    "vocab_size": 248320,
    "model_type": "qwen3_5_text",
}
PINNED_CONFIG = {
    "architectures": [ARCHITECTURE],
    "image_token_id": 248056,
    "language_model_only": False,
    "model_type": "qwen3_5",
    "tie_word_embeddings": False,
    "video_token_id": 248057,
    "vision_start_token_id": 248053,
    "vision_end_token_id": 248054,
    "vision_config": {
        "deepstack_visual_indexes": [],
        "depth": 2,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 64,
        "in_channels": 3,
        "intermediate_size": 128,
        "model_type": "qwen3_5",
        "num_heads": 2,
        "num_position_embeddings": 64,
        "out_hidden_size": 5120,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    },
    "text_config": PINNED_TEXT_CONFIG,
}

# Tiny checkpoint. At TP 2: 2 query heads and 1 KV head of head_dim 256 (the
# head_dim and the partial RoPE of the real model), 2 GDN key heads and 6
# value heads (GQA 3, as in the real model) of dim 32, and an MLP of 128 on
# each rank. Layers 0, 1, 3 and 4 are GDN, layer 2 is attention.
TINY_TEXT_OVERRIDES = {
    "hidden_size": 256,
    "intermediate_size": 256,
    "num_hidden_layers": 5,
    "layer_types": [
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
        "linear_attention",
    ],
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "linear_num_key_heads": 4,
    "linear_num_value_heads": 12,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 32,
    "vocab_size": 512,
    "max_position_embeddings": 4096,
    "mtp_num_hidden_layers": 0,
}
TINY_TP = 2
EXTRA_TENSORS = ("model.visual.patch_embed.proj.weight", "mtp.fc.weight")


def write_config(directory: str, text_overrides: dict | None = None) -> str:
    config = copy.deepcopy(PINNED_CONFIG)
    config["text_config"].update(copy.deepcopy(text_overrides or {}))
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    return directory


def hf_text_config(text_overrides: dict | None = None):
    from transformers import Qwen3_5TextConfig

    values = copy.deepcopy(PINNED_TEXT_CONFIG)
    values.update(copy.deepcopy(text_overrides or {}))
    values.pop("model_type")
    return Qwen3_5TextConfig(**values)


def load_text_stack_reference(model_checkpoint, dtype):
    """Load the text stack of the checkpoint as HF ``Qwen3_5ForCausalLM``."""
    from transformers import AutoConfig, Qwen3_5ForCausalLM

    config = AutoConfig.from_pretrained(model_checkpoint)
    text_config = copy.deepcopy(config.get_text_config())
    text_config._attn_implementation = "sdpa"
    model = Qwen3_5ForCausalLM.from_pretrained(
        model_checkpoint,
        config=text_config,
        dtype=dtype,
        key_mapping={r"^model\.language_model\.": "model."},
    )
    model.eval()
    return model


def make_tiny_checkpoint(directory: str, seed: int = 42, **text_overrides) -> str:
    """Save a random-weight tiny checkpoint in BF16 into ``directory``."""
    from safetensors.torch import save_file
    from transformers import Qwen3_5ForCausalLM

    overrides = {**copy.deepcopy(TINY_TEXT_OVERRIDES), **text_overrides}
    torch.manual_seed(seed)
    model = Qwen3_5ForCausalLM(hf_text_config(overrides))
    tensors = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("linear_attn.norm.weight"):
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif "norm" in name:
                param.normal_(0.0, 0.1)
            elif name.endswith("A_log"):
                param.uniform_(-1.0, 1.0)
            elif name.endswith("dt_bias"):
                param.normal_(0.0, 0.5)
            elif name.endswith("conv1d.weight"):
                param.normal_(0.0, 0.3)
            else:
                param.normal_(0.0, 0.05)
            if name == "lm_head.weight":
                key = name
            else:
                key = TEXT_PREFIX + name[len("model.") :]
            tensors[key] = param.detach().to(torch.bfloat16).contiguous()
    assert "lm_head.weight" in tensors
    for extra in EXTRA_TENSORS:
        tensors[extra] = torch.zeros(8, 8, dtype=torch.bfloat16)
    os.makedirs(directory, exist_ok=True)
    save_file(tensors, os.path.join(directory, "model.safetensors"))
    write_config(directory, overrides)
    return directory

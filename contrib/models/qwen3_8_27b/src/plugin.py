# SPDX-License-Identifier: Apache-2.0
"""Register the Neuron ``Qwen3_5ForConditionalGeneration`` (Qwen3.8-27B text) with vLLM.

Installed as a ``vllm.general_plugins`` entry point, so vLLM runs it in every
process it starts (front end, engine core, Neuron workers).
"""

ARCHITECTURE = "Qwen3_5ForConditionalGeneration"
IMPLEMENTATION = "qwen3_8_27b_neuron.factory:Qwen3_5ForConditionalGeneration"


def register() -> None:
    """Register the model. Safe to call more than once."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, IMPLEMENTATION)

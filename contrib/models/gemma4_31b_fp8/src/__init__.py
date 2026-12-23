# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 31B (text) in FP8 on one Trainium2 chip, as a vLLM plugin.

``pip install -e contrib/models/gemma4_31b_fp8`` adds a ``vllm.general_plugins`` entry point, so vLLM calls
``register()`` in every process. It replaces vLLM's own class for the Gemma 4 architectures, like
``contrib/models/gemma4``: install only one of the two packages in an environment.
"""

ARCHS = ("Gemma4ForConditionalGeneration", "Gemma4ForCausalLM")
IMPL = "gemma4_31b_fp8_neuron.factory:Gemma4FP8ForConditionalGeneration"


def register() -> None:
    """Make the model available to vLLM and to vLLM Neuron. Safe to call more than once."""
    from vllm import ModelRegistry

    from vllm_neuron.model import registry

    for arch in ARCHS:
        ModelRegistry.register_model(arch, IMPL)
    if getattr(registry.get_models, "_gemma4_31b_fp8", False):
        return
    original = registry.get_models

    def get_models():
        from .factory import Gemma4FP8ForConditionalGeneration

        models = [m for m in original() if m[0] not in ARCHS]
        return models + [(arch, Gemma4FP8ForConditionalGeneration) for arch in ARCHS]

    get_models._gemma4_31b_fp8 = True
    registry.get_models = get_models

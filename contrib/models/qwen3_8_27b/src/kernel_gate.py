# SPDX-License-Identifier: Apache-2.0
"""Kernel gates of the Qwen3.8 model.

``QWEN38_TORCH_KERNELS`` (comma list, or ``all``) forces the named call sites
onto the PyTorch path, to bisect a device mismatch. Names: ``mlp``,
``attn_proj``, ``attn_seg``, ``attn_dec``, ``gdn_proj``, ``gdn_conv``,
``gdn_cte``, ``gdn_oproj``.
"""

import os

from vllm_neuron.utils.neuron_utils import can_run_kernel

TORCH_KERNELS_ENV = "QWEN38_TORCH_KERNELS"


def torch_forced(name: str) -> bool:
    names = {n.strip() for n in os.environ.get(TORCH_KERNELS_ENV, "").split(",") if n.strip()}
    return "all" in names or name in names


def kernel_ok(name: str, x) -> bool:
    """``can_run_kernel(x)`` unless ``name`` is forced onto the torch path."""
    return can_run_kernel(x) and not torch_forced(name)

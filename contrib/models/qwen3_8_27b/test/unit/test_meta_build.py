# SPDX-License-Identifier: Apache-2.0
"""The weight-loader indices must stay on the CPU when the model is built on meta.

The runner builds the model under ``torch.device("meta")``. A CPU checkpoint
tensor indexed with a meta index gives uninitialized memory and no error, so
a meta RoPE permutation once loaded garbage into the q/k projection and norms.
"""

import torch

from _local_src import src_module


def test_rope_permutation_is_cpu_under_meta():
    layers = src_module("layers")
    with torch.device("meta"):
        perm = layers.rope_permutation(64, 256)
    assert perm.device.type == "cpu"
    x = torch.arange(256, dtype=torch.float32)
    assert torch.equal(x[perm].sort().values, x)

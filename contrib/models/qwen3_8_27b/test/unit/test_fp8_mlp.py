# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the opt-in W8A16 MLP (``QWEN38_FP8_MLP=1``)."""

import torch

from _local_src import src_module


def test_per_channel_fp8_roundtrip():
    fp8 = src_module("fp8_mlp")
    torch.manual_seed(0)
    w = torch.randn(512, 384) * torch.logspace(-2, 0, 384)  # very different column scales
    q, scale = fp8.quantize_per_output_channel(w)
    assert q.dtype == torch.float8_e4m3fn and scale.shape == (128, 384)
    err = (fp8.dequantize(q, scale, torch.float32) - w).norm() / w.norm()
    assert err < 0.04, err


def test_fp8_mlp_cpu_matches_bf16():
    fp8 = src_module("fp8_mlp")
    torch.manual_seed(0)
    h, i = 256, 384
    x = torch.randn(5, h, dtype=torch.bfloat16)
    g, u, d = (torch.randn(a, b) * 0.05 for a, b in ((h, i), (h, i), (i, h)))
    ref = (torch.nn.functional.silu(x.float() @ g) * (x.float() @ u)) @ d
    qs = [fp8.quantize_per_output_channel(w) for w in (g, u, d)]
    out = fp8.fp8_row_mlp(x, tuple(q for q, _ in qs), tuple(s for _, s in qs),
                          is_prefill=False, output_dtype=torch.bfloat16)
    rel = (out.float() - ref).norm() / ref.norm()
    assert out.shape == (5, h) and rel < 0.05, rel

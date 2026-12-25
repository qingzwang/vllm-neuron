# SPDX-License-Identifier: Apache-2.0
import importlib
import pkgutil

import numpy as np
import pytest
import torch

pytest.importorskip("nkilib")

from deepseek_v41_neuron.gk import kvstage, sampling, weights  # noqa: E402
from deepseek_v41_neuron.gk.sampling import Sampling, draw  # noqa: E402


def test_every_module_imports():
    import deepseek_v41_neuron as package

    for module in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
        importlib.import_module(module.name)


def test_draw_filters():
    logits = torch.log(torch.tensor([0.5, 0.3, 0.15, 0.05]))
    everything = [draw(logits, Sampling(1.0, seed=s), 0) for s in range(300)]
    assert set(everything) == {0, 1, 2, 3}
    assert {draw(logits, Sampling(1.0, top_k=2, seed=s), 0) for s in range(100)} == {0, 1}
    assert {draw(logits, Sampling(1.0, top_p=0.7, seed=s), 0) for s in range(100)} == {0, 1}
    assert {draw(logits, Sampling(1.0, min_p=0.25, seed=s), 0) for s in range(100)} == {0, 1, 2}
    assert draw(logits, Sampling(), 0) == 0 and draw(logits, Sampling(1.0, top_k=1), 0) == 0


def test_noise_keys_differ_by_seed_and_position():
    keys = np.stack([sampling.row_keys(sampling.fold_seed(s), np.arange(1000)) for s in range(20)])
    assert np.unique(keys).size > 0.999 * keys.size and keys.min() >= 0


def test_fp8_is_exact_for_the_checkpoints_values():
    codes = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    codes = codes[codes.isfinite()].view(1, -1) * 2.0**-9
    stored, scale = weights._fp8(codes, (1,))
    import ml_dtypes

    back = stored.numpy().view(ml_dtypes.float8_e4m3).astype(np.float32) * scale.numpy()
    assert np.log2(scale.item()) % 1 == 0
    exact = codes.abs().numpy() >= scale.item() * 2.0**-6  # normal numbers at the output's scale
    assert np.array_equal(back[exact], codes.numpy()[exact])


@pytest.mark.parametrize("context", [1 << 18, 1 << 20])
def test_stage_window_fits_the_buffer(context):
    window, size = kvstage.stage_window(context)
    assert window % kvstage.PIECE == 0
    assert kvstage.stage_layout(window)[1] <= size >= kvstage.context_layout(context)[1]
    end = 0
    for offset, item, count in kvstage.stage_layout(window)[0].values():
        assert offset >= end and offset % 4096 == 0
        end = offset + item * count

# SPDX-License-Identifier: Apache-2.0
"""The checkpoint, read in place: every rank maps the files and takes its part of each tensor. The worker sets DSV41_MODEL
to its directory."""

from __future__ import annotations

import functools
import importlib.util
import json
import os
import struct

import numpy as np
import torch
from safetensors import safe_open

ALL = slice(None)


def directory() -> str:
    value = os.environ.get("DSV41_MODEL", "")
    if not value:
        raise RuntimeError("the environment variable DSV41_MODEL is not set")
    return value


@functools.lru_cache(maxsize=1)
def config() -> dict:
    """The configuration of the reference implementation."""
    with open(os.path.join(directory(), "inference", "config.json")) as f:
        return json.load(f)


@functools.lru_cache(maxsize=1)
def reference_engram():
    """The reference implementation's Engram module: the hash multipliers, primes and token map."""
    spec = importlib.util.spec_from_file_location("dsv41_engram", os.path.join(directory(), "inference", "engram.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.lru_cache(maxsize=1)
def _files() -> dict:
    with open(os.path.join(directory(), "model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]


@functools.lru_cache(maxsize=None)
def _open(file: str):
    return safe_open(os.path.join(directory(), file), framework="pt", device="cpu")


def get(name: str) -> torch.Tensor:
    return _open(_files()[name]).get_tensor(name)


def fp32(name: str) -> torch.Tensor:
    return get(name).float()


def linear(name: str, rows: slice = ALL, columns: slice = ALL) -> torch.Tensor:
    """fp32 [out, in] of a part of an FP8 weight with a scale a 32 x 32 block, or of a plain one."""
    w = _open(_files()[name + ".weight"]).get_slice(name + ".weight")
    out = w[rows, columns].float()
    if w.get_dtype() == "F8_E4M3":
        block = [torch.arange(*part.indices(size)) // 32 for part, size in zip((rows, columns), w.get_shape())]
        out.mul_(get(name + ".scale").float()[block[0]][:, block[1]])
    return out


def memmap(name: str) -> np.ndarray:
    """The bytes of a tensor [rows, bytes a row], read when used."""
    file = os.path.join(directory(), _files()[name])
    with open(file, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        entry = json.loads(f.read(size))[name]
    first, last = entry["data_offsets"]
    data = np.memmap(file, dtype=np.uint8, mode="r", offset=8 + size + first, shape=(last - first,))
    return data.reshape(entry["shape"][0], -1)

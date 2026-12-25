# SPDX-License-Identifier: Apache-2.0
"""Sampling parameters, and what the host does of the sampling.

The target's head draws from softmax(logits / T) by adding Gumbel noise that is a hash of (request seed, position, token
id) (head_sample.py): a request is reproducible, and a draft that equals the token sampled in the row before it is what
the request would have drawn there. top-k, top-p and min-p need the whole distribution: rank 0 samples those requests
from their logits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

_MASK = 0x7FFFFFFF
_COLUMN_SALT = 0x1E3779B9
GREEDY_TEMPERATURE = 1e-5


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1  # < 1: all
    min_p: float = 0.0
    seed: int = 0

    @property
    def greedy(self) -> bool:
        return self.temperature < GREEDY_TEMPERATURE or self.top_k == 1

    @property
    def filtered(self) -> bool:
        return not self.greedy and (self.top_k > 1 or self.top_p < 1 or self.min_p > 0)


def draw(logits: torch.Tensor, sampling: Sampling, position: int) -> int:
    """A token for ``position`` from fp32 logits [vocabulary]."""
    if sampling.greedy:
        return int(logits.argmax())
    p = torch.softmax(logits / sampling.temperature, -1)
    if sampling.min_p > 0:
        p = torch.where(p >= sampling.min_p * p.max(), p, 0.0)
    if 0 < sampling.top_k < p.numel():
        p = torch.where(p >= torch.topk(p, sampling.top_k).values[-1], p, 0.0)
    if sampling.top_p < 1:
        ordered, index = torch.sort(p, descending=True)
        ordered[ordered.cumsum(0) - ordered > sampling.top_p * ordered.sum()] = 0
        p = torch.zeros_like(p).scatter(0, index, ordered)
    generator = torch.Generator().manual_seed((sampling.seed * 1000003 + position) & ((1 << 63) - 1))
    return int(torch.multinomial(p, 1, generator=generator))


def _mix(h: np.ndarray) -> np.ndarray:
    """head_sample._mix31_inplace on the host."""
    h = np.asarray(h, dtype=np.int64) & _MASK
    h = h ^ (h >> 16)
    h = (h * 0x05EBCA6B) & _MASK
    h = h ^ (h >> 13)
    h = (h * 0x42B2AE35) & _MASK
    return h ^ (h >> 16)


def fold_seed(seed: int) -> int:
    """64 bits -> 31."""
    s = int(seed) & ((1 << 64) - 1)
    word = (s ^ (s >> 32)) & 0xFFFFFFFF
    return (word ^ (word >> 31)) & _MASK


def row_keys(folded_seed: int, positions: np.ndarray) -> np.ndarray:
    return _mix(_mix(np.int64(folded_seed)) ^ (np.asarray(positions, dtype=np.int64) & _MASK)).astype(np.int32)


def column_tables(rank: int, shard: int, vocab: int, rows: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """The hash of each token id of a rank's vocabulary columns, and -inf on ids past the vocabulary, for every head row."""
    ids = rank * shard + np.arange(shard, dtype=np.int64)
    hashes = _mix(ids ^ _COLUMN_SALT).astype(np.int32)
    bias = np.where(ids >= vocab, -np.inf, 0.0).astype(np.float32)
    return tuple(np.ascontiguousarray(np.broadcast_to(a, (rows, shard))) for a in (hashes, bias))

# SPDX-License-Identifier: Apache-2.0
"""What the device needs to look up a token's Engram rows (engram_kernel.py): this rank's part of the two embedding tables
and the constants of the hash.

The reference hashes the n-grams (n = 2, 3, 4) that end at a position with 64-bit integers:

    p_s  = token_map[id(position - s)] * multiplier[layer, s]            s = 0 .. 3, below 2^63
    x_n  = p_0 ^ .. ^ p_(n - 1)
    row  = x_n mod prime[layer, n, head] + offset[layer, n, head]        8 heads

The device has 32-bit integers. A table holds the 9 limbs of 7 bits of every product; limbs XOR one by one, and
x mod p = sum(x_limb[k] * (2^(7 k) mod p)) mod p, where no term exceeds 2^31."""

import functools

import numpy as np
import torch

from .. import checkpoint as ck

LAYERS = (1, 14)
RANKS = 64
LIMBS, LIMB_BITS = 9, 7
SHIFTS = 4
HASHES = 24  # rows a token reads from a layer's table
PAD_ID = 2


@functools.lru_cache(maxsize=1)
def _hash() -> tuple:
    """(token map [V], multipliers [2, 4], primes [2, 24], offsets [2, 24]), int64."""
    from transformers import AutoTokenizer

    E, cfg = ck.reference_engram(), ck.config()
    token_map, size = E.build_compressed_token_map(AutoTokenizer.from_pretrained(ck.directory()))
    if size != cfg["engram_compressed_vocab_size"] or cfg["engram_pad_id"] != PAD_ID:
        raise ValueError(f"the tokenizer gives {size} Engram tokens, the model has {cfg['engram_compressed_vocab_size']}")
    names = ("layer_ids", "max_ngram_size", "n_heads", "vocab_size", "num_embeddings", "head_dim")
    args = type("Args", (), {f"engram_{n}": cfg[f"engram_{n}"] for n in names})
    layout = E.EngramLayout.from_args(args)
    multipliers = E.compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, size).numpy().astype(np.int64)
    primes = np.array(layout.primes, np.int64).reshape(2, HASHES)
    offsets = np.cumsum(primes, 1) - primes
    return np.asarray(token_map, np.int64), multipliers, primes, offsets


def _partitions(a, shape: tuple) -> torch.Tensor:
    """The same values on each of the 128 partitions."""
    return torch.from_numpy(np.ascontiguousarray(np.broadcast_to(a, (128, *shape))))


def resident(rank: int) -> dict:
    token_map, multipliers, primes, offsets = _hash()
    shift = np.arange(LIMBS) * LIMB_BITS
    products = token_map[:, None, None] * multipliers  # [V, layer, s]
    limbs = ((products[..., None] >> shift) & (2**LIMB_BITS - 1)).astype(np.uint8)
    powers = np.array([[[pow(2, int(s), int(p)) for s in shift] for p in row] for row in primes], np.int32)
    out, first, held = {}, [], []
    for k, layer in enumerate(LAYERS):
        out[f"eng_limb{k}"] = torch.from_numpy(np.ascontiguousarray(limbs[:, k].reshape(-1, SHIFTS * LIMBS)))
        for name, part in ((f"eng_wt{k}", "weight"), (f"eng_st{k}", "scale")):  # E4M3 rows [256], their 8 scales
            table = ck.memmap(f"layers.{layer}.engram.embed.{part}")
            rows = -(-len(table) // RANKS)
            own = table[rank * rows : (rank + 1) * rows]
            out[name] = torch.zeros(rows, table.shape[1], dtype=torch.uint8)
            out[name][: len(own)] = torch.from_numpy(np.array(own))
        first.append(rank * rows)
        held.append(len(own))
    out["eng_cc"] = _partitions(powers, (2, HASHES, LIMBS))
    out["eng_pc"] = _partitions(primes.astype(np.int32), (2, HASHES))
    out["eng_oc"] = _partitions(offsets.astype(np.int32), (2, HASHES))
    out["eng_ic"] = _partitions((1.0 / primes).astype(np.float32), (2, HASHES))
    for name, rows in (("eng_sfirst", first), ("eng_sheld", held)):
        out[name] = _partitions(np.array(rows, np.int32)[:, None], (2, HASHES))
    return out

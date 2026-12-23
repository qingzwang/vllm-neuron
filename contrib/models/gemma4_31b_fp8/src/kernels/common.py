# SPDX-License-Identifier: Apache-2.0
"""Helpers shared by the NKI kernels of this model."""

from __future__ import annotations

import hashlib
import inspect
import sys

import nki
import nki.isa as nisa
import nki.language as nl

P = 128  # partitions
HWDGE = nisa.dge_mode.hwdge
# The attention output is stored times this factor, to be cast to FP8 (at most 240): it averages RMS-normalized values,
# whose elements are at most sqrt(head_dim) = 22.7.
ATTENTION_SCALE = 10.0


def jit(fn):
    """``nki.jit`` in trace mode. Compile caches key a kernel by its name, so the module's source digest goes into it."""
    source = inspect.getsource(sys.modules[fn.__module__]) + inspect.getsource(sys.modules[__name__])
    fn.__name__ = fn.__qualname__ = f"{fn.__name__}_{hashlib.sha256(source.encode()).hexdigest()[:12]}"
    return nki.jit(mode="trace")(fn)


def tiles(total: int, width: int) -> list[tuple[int, int]]:
    return [(i, min(width, total - i)) for i in range(0, total, width)]


def sbuf(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def psum(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.psum)


def hbm(shape, dtype=nl.bfloat16):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.shared_hbm)


def broadcast(src, n: int, offset: int = 0):
    """``n`` consecutive elements of ``src`` (2-D), the same on every partition."""
    out = sbuf((P, n), src.dtype)
    nisa.dma_copy(dst=out, src=src.ap(pattern=[[0, P], [1, n]], offset=offset))
    return out


def rms_inverse(x, rows: int, n: int, eps: float):
    """``(mean(x^2) + eps)^-0.5`` of the ``n`` columns, per partition."""
    squares, total, mean, inv = sbuf((P, n)), sbuf((P, 1)), sbuf((P, 1)), sbuf((P, 1))
    nisa.activation_reduce(
        dst=squares[0:rows, 0:n], op=nl.square, data=x, reduce_op=nl.add, reduce_res=total[0:rows, 0:1]
    )
    nisa.tensor_scalar(
        dst=mean[0:rows, 0:1], data=total[0:rows, 0:1], op0=nl.multiply, operand0=1.0 / n, op1=nl.add, operand1=eps
    )
    nisa.activation(dst=inv[0:rows, 0:1], op=nl.rsqrt, data=mean[0:rows, 0:1])
    return inv


def transpose(x, blocks: int, rows: int, dtype=nl.bfloat16, out=None):
    """BF16 ``x [rows, blocks * 128]`` -> ``[128, blocks, rows]`` in ``dtype``."""
    if out is None:
        out = sbuf((P, blocks, P), dtype)
    for k in range(blocks):
        t = psum((P, P), nl.bfloat16)
        nisa.nc_transpose(dst=t[0:P, 0:rows], data=x[0:rows, k * P : (k + 1) * P])
        engine = nisa.engine.scalar if k % 2 else nisa.engine.vector
        nisa.tensor_copy(dst=out[0:P, k, 0:rows], src=t[0:P, 0:rows], engine=engine)
    return out

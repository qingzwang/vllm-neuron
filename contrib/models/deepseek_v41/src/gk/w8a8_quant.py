# SPDX-License-Identifier: Apache-2.0
"""FP8 activations for the drafter's expert gate/up projection: its matmuls then use the PE's double_row mode, twice the
rate of bf16 x FP8.

double_row contracts 256 inputs at once, so a row has one scale for all inputs of a program. The layer quantises the rows
before it gathers them (moe.py) and registers them here (``_cache``, ``REQUIRED``); the kernel library's projection finds
them through its ``_w8a8`` hook (nk.py). ``quantize_tokens`` also handles inputs that were not registered:
x ~ xq * s with s = the row's largest magnitude / 240."""

import nki.isa as nisa
import nki.language as nl

FP8_MAX = 240.0  # trn2 float8_e4m3 (the weights' format; OCP e4m3fn would be 448)
_P = 128
_cache = {}  # id(hidden) -> (hidden, xq, s): the four local experts of a layer share one quantized hidden
REQUIRED = set()  # the dispatch's stand-in hiddens (moe.py): only their registered activation may be read


def quantize_tokens(x, T: int, K: int, t_major: bool):
    """(xq [128, K, T] fp8, s [T, 1] fp32) for the hidden x; t_major: x is [128, T, K]."""
    hit = _cache.get(id(x))
    if hit is not None and hit[0] is x:
        return hit[1], hit[2]
    # tensor_reduce reduces trailing contiguous dims only, so the reduction reads a [128, T, K] tile: the gate/up
    # hidden (H0_T_H1) as is, the down input [I0, I1, T] through one transposing copy
    if t_major:
        xt, xv = x, x.permute((0, 2, 1))  # xv: [128, K, T] view, the quantized copy's layout
    else:
        xv = x
        xt = nl.ndarray((_P, T, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=xt, src=x.permute((0, 2, 1)))
    hi = nl.ndarray((_P, T), dtype=nl.float32, buffer=nl.sbuf)
    lo = nl.ndarray((_P, T), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=hi, op=nl.maximum, data=xt, axis=2)
    nisa.tensor_reduce(dst=lo, op=nl.minimum, data=xt, axis=2)
    amax = nl.ndarray((_P, T), dtype=nl.float32, buffer=nl.sbuf)
    # amax = max(hi, -lo)
    nisa.scalar_tensor_tensor(dst=amax, data=lo, op0=nl.multiply, operand0=-1.0, op1=nl.maximum, operand1=hi)
    m = nl.ndarray((1, T), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_partition_reduce(dst=m, op=nl.maximum, data=amax)
    s = nl.ndarray((1, T), dtype=nl.float32, buffer=nl.sbuf)
    # s = max(amax, tiny) / FP8_MAX
    nisa.tensor_scalar(dst=s, data=m, op0=nl.maximum, operand0=1e-12, op1=nl.multiply, operand1=1.0 / FP8_MAX)
    inv = nl.ndarray((1, T), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=inv, data=s)
    # inv to every partition: ones[1, 128]^T @ inv[1, T] on the Tensor Engine (K = 1)
    ones = nl.ndarray((1, _P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    inv_ps = nl.ndarray((_P, T), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=inv_ps, stationary=ones, moving=inv)
    inv_b = nl.ndarray((_P, T), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=inv_b, src=inv_ps)
    xq = nl.ndarray((_P, K, T), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=xq, data1=xv, data2=inv_b.expand_dim(1).broadcast(1, K), op=nl.multiply)
    # s as a per-partition column [T, 1]: s[1, T]^T @ 1[1, 1]
    one = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=one, value=1.0)
    s_ps = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=s_ps, stationary=s, moving=one)
    s_col = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=s_col, src=s_ps)
    _cache[id(x)] = (x, xq, s_col)
    return xq, s_col

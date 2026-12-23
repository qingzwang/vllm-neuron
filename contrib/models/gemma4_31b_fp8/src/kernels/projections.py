# SPDX-License-Identifier: Apache-2.0
"""Projection kernels of one tensor-parallel rank (LNC 1) with the RMSNorms and residual adds fused in.

A weight ``[K, N_total]`` is stored pre-tiled as ``[n, 128, K / 128, N]`` (``tile_weight``): partition = contraction
dimension, ``N`` output columns per tile. FP8 weights have one FP32 scale per output column, ``[n, N]``.
The activations are FP8 too, as the checkpoint's scheme prescribes; FP8 x FP8 matmuls run at twice the rate. The LM head
is not quantized.
Each weight tile is read from HBM once and used for every token tile (128 tokens), so prefill tokens that share a step
with decode tokens add compute but no weight traffic.
"""

from __future__ import annotations

import nki.isa as nisa
import nki.language as nl

from .common import ATTENTION_SCALE, P, broadcast, hbm, jit, psum, rms_inverse, sbuf, tiles, transpose

EPS = 1e-6
FP8 = nl.float8_e4m3
CHUNK = 768  # columns


def _residual_and_prenorm(y, residual, w_post, w_pre, layer_scalar, h_out, dtype=FP8):
    """``h = (residual + rmsnorm(y) * w_post) * layer_scalar`` (``h = residual`` when ``y`` is None), stored in ``h_out``.

    Returns ``(t0, rows, x^T, scale)`` per token tile, with ``rmsnorm(h) * w_pre = x * scale``. The work goes in chunks of
    columns, so that the engines overlap.
    """
    T, H = residual.shape
    pre = broadcast(w_pre.reshape((1, H)), H)
    if y is not None:
        post = broadcast(w_post.reshape((1, H)), H)
    if layer_scalar is not None:
        scalar = broadcast(layer_scalar.reshape((1, 1)), 1)
    chunks = [slice(c, c + CHUNK) for c in range(0, H, CHUNK)]
    out = []
    for t0, rows in tiles(T, P):
        r = sbuf((P, H), nl.bfloat16)
        nisa.dma_copy(dst=r[0:rows, 0:H], src=residual[t0 : t0 + rows, 0:H])
        h = r
        if y is not None:
            yt, h = sbuf((P, H), nl.bfloat16), sbuf((P, H), nl.bfloat16)
            nisa.dma_copy(dst=yt[0:rows, 0:H], src=y[t0 : t0 + rows, 0:H])
            inv = rms_inverse(yt[0:rows, 0:H], rows, H, EPS)
        sums, x = [_SumOfSquares(len(chunks)) for _ in range(2)], sbuf((P, H), nl.bfloat16)
        for i, cols in enumerate(chunks):
            if y is not None:
                scaled, total = sbuf((P, CHUNK), nl.bfloat16), h[0:rows, cols]
                nisa.tensor_tensor(dst=scaled[0:rows], data1=yt[0:rows, cols], data2=post[0:rows, cols], op=nl.multiply)
                if layer_scalar is not None:
                    total = sbuf((P, CHUNK), nl.bfloat16)[0:rows]
                nisa.scalar_tensor_tensor(
                    dst=total, data=scaled[0:rows], op0=nl.multiply, operand0=inv[0:rows, 0:1],
                    op1=nl.add, operand1=r[0:rows, cols],
                )  # fmt: skip
                if layer_scalar is not None:
                    nisa.tensor_scalar(dst=h[0:rows, cols], data=total, op0=nl.multiply, operand0=scalar[0:rows, 0:1])
            sums[0].add(i, h[0:rows, cols])
            nisa.tensor_tensor(dst=x[0:rows, cols], data1=h[0:rows, cols], data2=pre[0:rows, cols], op=nl.multiply)
            if dtype == FP8:
                sums[1].add(i, x[0:rows, cols])
        if y is not None and h_out is not None:
            nisa.dma_copy(dst=h_out[t0 : t0 + rows, 0:H], src=h[0:rows, 0:H])
        inv = sums[0].inverse_root(rows, 1.0 / H)
        if dtype == FP8:
            xt, down = _quantize(x[0:rows, 0:H], rows, H, sums[1])
            scale = sbuf((P, 1))
            nisa.tensor_tensor(dst=scale[0:rows], data1=inv[0:rows], data2=down[0:rows], op=nl.multiply)
            out.append((t0, rows, xt, scale))
        else:
            out.append((t0, rows, transpose(x[0:rows, 0:H], H // P, rows), inv))
    return out


class _SumOfSquares:
    """Sum of the squares of every row, accumulated over ``n`` chunks of columns on the Scalar engine."""

    def __init__(self, n: int):
        self.parts = sbuf((P, n))

    def add(self, i: int, x):
        rows, columns = x.shape
        squares = sbuf((P, columns))
        nisa.activation_reduce(
            dst=squares[0:rows], op=nl.square, data=x, reduce_op=nl.add, reduce_res=self.parts[0:rows, i : i + 1]
        )

    def inverse_root(self, rows: int, factor: float):
        """``(sum * factor + EPS)^-0.5``, [128, 1]."""
        total, scaled, inv = sbuf((P, 1)), sbuf((P, 1)), sbuf((P, 1))
        nisa.tensor_reduce(dst=total[0:rows], data=self.parts[0:rows], op=nl.add, axis=1)
        nisa.tensor_scalar(
            dst=scaled[0:rows], data=total[0:rows], op0=nl.multiply, operand0=factor, op1=nl.add, operand1=EPS
        )
        nisa.activation(dst=inv[0:rows], op=nl.rsqrt, data=scaled[0:rows])
        return inv


def _quantize(x, rows: int, n: int, squares: _SumOfSquares):
    """``x [rows, n]`` -> (``x^T [128, n / 128, rows]`` in FP8, the factor ``[128, 1]`` back to x).

    The norm of a row maps to 224. No element can exceed it, and a typical one, ``224 / sqrt(n)``, is still far above the
    subnormal numbers of FP8, so this is as precise as scaling with the largest element, which takes longer to find.
    """
    up, down = squares.inverse_root(rows, 224.0**-2), sbuf((P, 1))
    nisa.reciprocal(dst=down[0:rows], data=up[0:rows])
    out = sbuf((P, n // P, P), FP8)
    for c, width in tiles(n, CHUNK):
        y = sbuf((P, width), nl.bfloat16)
        nisa.tensor_scalar(dst=y[0:rows], data=x[0:rows, c : c + width], op0=nl.multiply, operand0=up[0:rows, 0:1])
        transpose(y[0:rows], width // P, rows, FP8, out=out[0:P, c // P : (c + width) // P, 0:P])
    return out, down


def _load_weight(w, n: int):
    _, _, K, N = w.shape
    out = sbuf((P, K, N), w.dtype)
    nisa.dma_copy(dst=out, src=w[n, 0:P, 0:K, 0:N])
    return out


def _matmul(xt, w, rows: int):
    _, K, N = w.shape
    out = psum((P, N))
    for k in range(K):
        nisa.nc_matmul(dst=out[0:rows, 0:N], stationary=xt[0:P, k, 0:rows], moving=w[0:P, k, 0:N], accumulate=k > 0)
    return out


def _matmul_fp8(xt, w, rows: int):
    """FP8 x FP8 takes a contraction of 256 per instruction, in the time of 128 with BF16."""
    _, K, N = w.shape
    out = psum((P, N))
    for k in range(0, K - 1, 2):
        nisa.nc_matmul(
            dst=out[0:rows, 0:N], stationary=xt[0:P, k : k + 2, 0:rows], moving=w[0:P, k : k + 2, 0:N],
            accumulate=k > 0, perf_mode=nisa.matmul_perf_mode.double_row,
        )  # fmt: skip
    if K % 2:
        nisa.nc_matmul(dst=out[0:rows, 0:N], stationary=xt[0:P, K - 1, 0:rows], moving=w[0:P, K - 1, 0:N], accumulate=True)
    return out


def _rescale(x, factor, column_scale, rows: int, N: int, dtype=nl.float32):
    out = sbuf((P, N), dtype)
    nisa.scalar_tensor_tensor(
        dst=out[0:rows, 0:N], data=x[0:rows, 0:N], op0=nl.multiply, operand0=factor,
        op1=nl.multiply, operand1=column_scale[0:rows, 0:N],
    )  # fmt: skip
    return out


def gemma4_qkv(y, residual, w_post, w_pre, layer_scalar, w, scale, q_norm, k_norm, cos, sin, head_dim, k_is_v):
    """Previous layer's post-MLP norm + residual + layer scalar, input norm, QKV, QK/V norms, RoPE.

    Args:
        y, residual: [T, H] BF16 MLP output (all-reduced) and residual; ``y`` None in the first layer.
        w_post, w_pre [H] BF16, layer_scalar [1] FP32.
        w, scale: pre-tiled weight with N = 512, columns Q (4 heads), K (512), V (512, absent when ``k_is_v``).
        q_norm, k_norm [head_dim]; cos, sin [T, head_dim / 2] FP32.
    Returns q ``[T, 4 * head_dim]``, kv ``[T, 1024]`` (rotated K | V: one cache row per token), h ``[T, H]`` when y is given.
    """
    T, H = residual.shape
    n_tiles, _, _, N = w.shape
    d, half, q_tiles = head_dim, head_dim // 2, 4 * head_dim // N
    q, kv, h = hbm((T, 4 * d)), hbm((T, 1024)), hbm((T, H)) if y is not None else None
    token_tiles = _residual_and_prenorm(y, residual, w_post, w_pre, layer_scalar, h)
    qn, kn, angles = broadcast(q_norm.reshape((1, d)), d), broadcast(k_norm.reshape((1, d)), d), []
    for t0, rows, _, _ in token_tiles:
        c, s = sbuf((P, half)), sbuf((P, half))
        nisa.dma_copy(dst=c[0:rows, 0:half], src=cos[t0 : t0 + rows, 0:half])
        nisa.dma_copy(dst=s[0:rows, 0:half], src=sin[t0 : t0 + rows, 0:half])
        angles.append((c, s))

    def normed(x, offset, rows, weight, dtype=nl.float32):
        head = x[0:rows, offset : offset + d]
        inv, out = rms_inverse(head, rows, d, EPS), sbuf((P, d), dtype)
        if weight is None:
            nisa.tensor_scalar(dst=out[0:rows, 0:d], data=head, op0=nl.multiply, operand0=inv[0:rows, 0:1])
        else:
            nisa.scalar_tensor_tensor(
                dst=out[0:rows, 0:d], data=head, op0=nl.multiply, operand0=inv[0:rows, 0:1],
                op1=nl.multiply, operand1=weight[0:rows, 0:d],
            )  # fmt: skip
        return out

    def rotate(x, rows, c, s, out, offset):
        for a, ca, b, cb, op, o in ((0, c, half, s, nl.subtract, 0), (half, c, 0, s, nl.add, half)):
            u, v = sbuf((P, half)), sbuf((P, half))
            nisa.tensor_tensor(dst=u[0:rows, 0:half], data1=x[0:rows, a : a + half], data2=ca[0:rows, 0:half], op=nl.multiply)
            nisa.tensor_tensor(dst=v[0:rows, 0:half], data1=x[0:rows, b : b + half], data2=cb[0:rows, 0:half], op=nl.multiply)
            nisa.tensor_tensor(
                dst=out[0:rows, offset + o : offset + o + half], data1=u[0:rows, 0:half], data2=v[0:rows, 0:half], op=op
            )

    for n in range(n_tiles):
        weight, column_scale = _load_weight(w, n), broadcast(scale, N, n * N)
        for (t0, rows, xt, row_scale), (c, s) in zip(token_tiles, angles):
            x = _rescale(_matmul_fp8(xt, weight, rows), row_scale[0:rows, 0:1], column_scale, rows, N)
            if n <= q_tiles:  # Q tiles, then the K tile
                out = sbuf((P, N), nl.bfloat16)
                for a in range(0, N, d):
                    rotate(normed(x, a, rows, qn if n < q_tiles else kn), rows, c, s, out, a)
                if n < q_tiles:
                    nisa.dma_copy(dst=q[t0 : t0 + rows, n * N : (n + 1) * N], src=out[0:rows, 0:N])
                else:
                    nisa.dma_copy(dst=kv[t0 : t0 + rows, 0:512], src=out[0:rows, 0:N])
            if n > q_tiles or (k_is_v and n == q_tiles):
                for a in range(0, N, d):
                    v = normed(x, a, rows, None, nl.bfloat16)
                    nisa.dma_copy(dst=kv[t0 : t0 + rows, 512 + a : 512 + a + d], src=v[0:rows, 0:d])
    return (q, kv) if h is None else (q, kv, h)


def gemma4_o_proj(a, w, scale):
    """``a [T, 4 * head_dim]`` (attention output times ``ATTENTION_SCALE``) times the output projection -> ``[T, H]``, to be all-reduced."""
    T, D = a.shape
    n_tiles, _, K, N = w.shape
    out, token_tiles = hbm((T, n_tiles * N)), []
    for t0, rows in tiles(T, P):
        x = sbuf((P, D), nl.bfloat16)
        nisa.dma_copy(dst=x[0:rows, 0:D], src=a[t0 : t0 + rows, 0:D])
        token_tiles.append((t0, rows, transpose(x, K, rows, dtype=FP8)))
    for n in range(n_tiles):
        weight, column_scale = _load_weight(w, n), broadcast(scale, N, n * N)
        for t0, rows, xt in token_tiles:
            p = _matmul_fp8(xt, weight, rows)
            o = _rescale(p, 1 / ATTENTION_SCALE, column_scale, rows, N, nl.bfloat16)
            nisa.dma_copy(dst=out[t0 : t0 + rows, n * N : (n + 1) * N], src=o[0:rows, 0:N])
    return out


def gemma4_mlp(y, residual, w_post, w_pre, w_gate, w_up, w_down, s_gate, s_up, s_down):
    """Post-attention norm + residual, pre-MLP norm, GeGLU.

    Returns the MLP output ``[T, H]`` (to be all-reduced) and the new residual ``[T, H]``.
    """
    T, H = residual.shape
    n_mid, _, _, NI = w_gate.shape
    n_out, _, KI, NH = w_down.shape
    out, h = hbm((T, H)), hbm((T, H))
    token_tiles = _residual_and_prenorm(y, residual, w_post, w_pre, None, h)
    mid = [(sbuf((P, n_mid * NI), nl.bfloat16), _SumOfSquares(n_mid)) for _ in token_tiles]
    for n in range(n_mid):
        gate_w, up_w = _load_weight(w_gate, n), _load_weight(w_up, n)
        gate_s, up_s = broadcast(s_gate, NI, n * NI), broadcast(s_up, NI, n * NI)
        for (_, rows, xt, row_scale), (m, squares) in zip(token_tiles, mid):
            gate = _rescale(_matmul_fp8(xt, gate_w, rows), row_scale[0:rows, 0:1], gate_s, rows, NI)
            up = _rescale(_matmul_fp8(xt, up_w, rows), row_scale[0:rows, 0:1], up_s, rows, NI)
            act = sbuf((P, NI))
            nisa.activation(dst=act[0:rows, 0:NI], op=nl.gelu_apprx_tanh, data=gate[0:rows, 0:NI])
            nisa.tensor_tensor(
                dst=m[0:rows, n * NI : (n + 1) * NI], data1=act[0:rows, 0:NI], data2=up[0:rows, 0:NI], op=nl.multiply
            )
            squares.add(n, m[0:rows, n * NI : (n + 1) * NI])
    quantized = []
    for (_, rows, _, _), (m, squares) in zip(token_tiles, mid):
        quantized.append(_quantize(m[0:rows, 0 : KI * P], rows, KI * P, squares))
    for n in range(n_out):
        weight, column_scale = _load_weight(w_down, n), broadcast(s_down, NH, n * NH)
        for (t0, rows, _, _), (xt, down) in zip(token_tiles, quantized):
            o = _rescale(_matmul_fp8(xt, weight, rows), down[0:rows, 0:1], column_scale, rows, NH, nl.bfloat16)
            nisa.dma_copy(dst=out[t0 : t0 + rows, n * NH : (n + 1) * NH], src=o[0:rows, 0:NH])
    return out, h


def gemma4_lm_head(y, residual, w_post, w_pre, layer_scalar, w):
    """Last layer's post-MLP norm + residual + layer scalar, final norm, LM head (BF16) -> FP32 logits of the vocab shard."""
    n_tiles, _, _, N = w.shape
    out = hbm((residual.shape[0], n_tiles * N), nl.float32)
    token_tiles = _residual_and_prenorm(y, residual, w_post, w_pre, layer_scalar, None, nl.bfloat16)
    for n in range(n_tiles):
        weight = _load_weight(w, n)
        for t0, rows, xt, inv in token_tiles:
            p, o = _matmul(xt, weight, rows), sbuf((P, N))
            nisa.tensor_scalar(dst=o[0:rows, 0:N], data=p[0:rows, 0:N], op0=nl.multiply, operand0=inv[0:rows, 0:1])
            nisa.dma_copy(dst=out[t0 : t0 + rows, n * N : (n + 1) * N], src=o[0:rows, 0:N])
    return out


qkv_kernel = jit(gemma4_qkv)
o_proj_kernel = jit(gemma4_o_proj)
mlp_kernel = jit(gemma4_mlp)
lm_head_kernel = jit(gemma4_lm_head)


def tile_weight(w, N: int):
    """``[K, N_total]`` -> ``[N_total / N, 128, K / 128, N]``."""
    K, total = w.shape
    return w.view(K // P, P, total // N, N).permute(2, 1, 0, 3).contiguous()

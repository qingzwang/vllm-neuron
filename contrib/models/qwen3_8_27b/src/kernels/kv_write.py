# SPDX-License-Identifier: Apache-2.0
"""NKI KV-cache write for the K^T cache layout (see ``attn_decode``).

Why: in the K^T layout a token's K is one column of a ``[d 256, 512 tokens]``
sub-block, i.e. 256 single elements 512 apart. ``index_put_`` on that becomes a
software-DGE indirect DMA with one descriptor per byte (FP8): 1024 tokens x 256 =
262k descriptors, 10-20 ms per attention layer in a prefill step. Here each token
is one hardware-DGE DMA (a strided 256-element pattern), and V one contiguous row.

The kernel writes into the K and V cache tensors in place (pass the very tensors the
graph takes as inputs, and read the kernel's outputs afterwards: a slice of a
mutated tensor handed to another kernel makes the compiler copy it).
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

P = 128
D = 256
K_SUB = 512
HWDGE = nisa.dge_mode.hwdge


U = 64  # tokens per core per 128-token tile: each core takes one half of every tile


def kv_write_kernel(k_cache, v_cache, k, v, k_base, v_base, fast):
    """Write ``k, v [n, 256]`` (cache dtype) into ``k_cache`` / ``v_cache``.

    Args:
        k_cache, v_cache: the caches (any shape, contiguous, 1-byte elements).
        k, v: [n, 256] rows to write, the caches' dtype; ``n`` even.
        k_base: [1, n] int32 element offset in ``k_cache`` of token i's K^T column (row d
            at ``k_base + d * 512``).
        v_base: [1, n] int32 element offset in ``v_cache`` of token i's V row (contiguous 256).
        fast: [1, 4 * T] int32 per 64-token unit u (``T = ceil(n / 64)``), see tile_flags:
            ``[k_fast, k_slow, v_fast, v_slow]`` at ``4 u``. k_fast = 1 when the unit's 64
            tokens have consecutive K^T columns of one sub-block (one PE transpose and two
            DMAs of 64-byte rows), v_fast = 1 when their V rows are consecutive (one DMA).
            Else the unit's tokens go one DMA each (``*_slow``).

    The two cores of an LNC 2 pair take the two halves of every 128-token tile, so they run
    the same control flow (different loop structures per core fail to compile).
    Returns ``(k_cache, v_cache)`` (aliased).
    """
    n = k.shape[0]
    kernel_assert(n % 2 == 0, "the token count must be even")

    def flat(t):
        total = 1
        for s in t.shape:
            total *= s
        return t.reshape((total, 1))

    kc1, vc1 = flat(k_cache), flat(v_cache)
    n_prg = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    cores = [nl.program_id(0)] if n_prg == 2 else [0, 1]
    def staged(src, width):
        # DMA in, then through the Vector engine before any register load (a register load
        # right after the DMA can read stale SBUF).
        raw = nl.ndarray((1, U if width <= U else width), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=raw[0:1, 0:width], src=src)
        out = nl.ndarray((1, U if width <= U else width), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=out[0:1, 0:width], src=raw[0:1, 0:width], engine=nisa.engine.vector)
        return out

    for c in cores:
        for t0 in range(0, n, 2 * U):
            rows = min(2 * U, n - t0)
            h = rows // 2
            j0 = t0 + c * h  # this core's first token of the tile (dynamic in c: HBM offsets only)
            ks = nl.ndarray((U, D), dtype=k.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=ks[0:h, 0:D], src=k[nl.ds(j0, h), 0:D])
            vs = nl.ndarray((U, D), dtype=v.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=vs[0:h, 0:D], src=v[nl.ds(j0, h), 0:D])
            kb = staged(k_base[0:1, nl.ds(j0, h)], h)  # this core's offsets, at [0, h)
            vb = staged(v_base[0:1, nl.ds(j0, h)], h)

            def slow_k(_, ks=ks, kb=kb, h=h):
                for r in range(h):
                    nisa.dma_copy(
                        dst=kc1.ap(pattern=[[K_SUB * D, 1], [K_SUB, D]], offset=0,
                                   scalar_offset=nisa.scalar_load(kb[0:1, r:r + 1]), indirect_dim=0),
                        src=ks[r:r + 1, 0:D], dge_mode=HWDGE,
                        engine=nisa.engine.sync if r % 2 == 0 else nisa.engine.scalar,
                    )

            def slow_v(_, vs=vs, vb=vb, h=h):
                for r in range(h):
                    nisa.dma_copy(
                        dst=vc1.ap(pattern=[[D, 1], [1, D]], offset=0,
                                   scalar_offset=nisa.scalar_load(vb[0:1, r:r + 1]), indirect_dim=0),
                        src=vs[r:r + 1, 0:D], dge_mode=HWDGE,
                        engine=nisa.engine.scalar if r % 2 == 0 else nisa.engine.sync,
                    )

            if h == U:
                u = t0 // U + c  # this core's unit

                def fast_k(_, ks=ks, kb=kb):
                    kf = nl.ndarray((U, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=kf, src=ks)
                    kt = nl.ndarray((P, 2, U), dtype=k.dtype, buffer=nl.sbuf)
                    for dt in range(D // P):
                        t_ps = nl.ndarray((P, U), dtype=nl.bfloat16, buffer=nl.psum)
                        nisa.nc_transpose(dst=t_ps, data=kf[0:U, dt * P:(dt + 1) * P])
                        nisa.tensor_copy(dst=kt[0:P, dt, 0:U], src=t_ps)
                    for dt in range(D // P):
                        nisa.dma_copy(
                            dst=kc1.ap(pattern=[[K_SUB, P], [1, U]], offset=dt * P * K_SUB,
                                       scalar_offset=nisa.scalar_load(kb[0:1, 0:1]), indirect_dim=0),
                            src=kt[0:P, dt, 0:U], dge_mode=HWDGE,
                            engine=nisa.engine.sync if dt == 0 else nisa.engine.scalar,
                        )

                def fast_v(_, vs=vs, vb=vb):
                    nisa.dma_copy(
                        dst=vc1.ap(pattern=[[D, U], [1, D]], offset=0,
                                   scalar_offset=nisa.scalar_load(vb[0:1, 0:1]), indirect_dim=0),
                        src=vs[0:U, 0:D], dge_mode=HWDGE, engine=nisa.engine.scalar,
                    )

                fl = staged(fast[0:1, nl.ds(4 * u, 4)], 4)
                nl.fori_loop(0, nisa.scalar_load(fl[0:1, 0:1]), fast_k, unroll=False)
                nl.fori_loop(0, nisa.scalar_load(fl[0:1, 1:2]), slow_k, unroll=False)
                nl.fori_loop(0, nisa.scalar_load(fl[0:1, 2:3]), fast_v, unroll=False)
                nl.fori_loop(0, nisa.scalar_load(fl[0:1, 3:4]), slow_v, unroll=False)
            else:
                slow_k(0)
                slow_v(0)
    return k_cache, v_cache


def kernel_assert(condition: bool, text: str) -> None:
    assert condition, f"[NCC_INKI016] Kernel validation exception: {text}"


def tile_flags(k_base, v_base, valid=None):
    """[1, 4 T] int32 fast/slow flags per 64-token unit (torch, traceable). See the kernel.
    ``valid`` [n] bool: a unit of padding tokens only takes the fast path."""
    import torch

    n = k_base.shape[-1]
    T = -(-n // U)
    pad = T * U - n
    kb = k_base.reshape(-1).to(torch.int64)
    vb = v_base.reshape(-1).to(torch.int64)
    if pad:
        kb = torch.cat([kb, kb.new_full((pad,), -(10**9))])
        vb = torch.cat([vb, vb.new_full((pad,), -(10**9))])
    kb, vb = kb.view(T, U), vb.view(T, U)
    ar = torch.arange(U, device=kb.device, dtype=torch.int64)
    # consecutive columns of one sub-block: base + r for every r, and no column wrap
    kf = ((kb - kb[:, :1]) == ar).all(1) & ((kb[:, 0] % K_SUB) + U <= K_SUB)
    vf = ((vb - vb[:, :1]) == ar * D).all(1)
    if valid is None:
        live = torch.ones(T, dtype=torch.bool, device=kb.device)
    else:
        va = valid.reshape(-1).to(torch.bool)
        if pad:
            va = torch.cat([va, va.new_zeros(pad)])
        live = va.view(T, U).any(1)
    # A unit of padding only (all at the null block 0) takes the fast path: one cheap
    # write of garbage into block 0. (Skipping it, both loop counts 0, hung on hardware.)
    kf, vf = kf | ~live, vf | ~live
    ks, vs = ~kf, ~vf
    return torch.stack([kf, ks, vf, vs], 1).to(torch.int32).reshape(1, 4 * T).contiguous()


kv_write_jit = nki.jit(kv_write_kernel)

_SHIM = None


def _shim():
    global _SHIM
    if _SHIM is None:
        import hashlib
        import inspect
        import sys

        digest = hashlib.sha256(inspect.getsource(sys.modules[__name__]).encode()).hexdigest()[:12]

        def trace(k_cache, v_cache, k, v, k_base, v_base, fast):
            return kv_write_kernel(k_cache, v_cache, k, v, k_base, v_base, fast)

        # Compile caches key an NKI kernel by its name: put the source digest in it.
        trace.__name__ = trace.__qualname__ = f"qwen38_kv_write_{digest}"
        _SHIM = nki.jit(mode="trace")(trace)
    return _SHIM


def prepare():
    """Build the kernel shim (reads this module's source: call it outside a traced region)."""
    _shim()


def kv_write(k_cache, v_cache, k, v, k_base, v_base, valid=None):
    """In-graph call: writes into ``k_cache`` / ``v_cache`` in place (aliased outputs). ``valid`` [n]
    bool marks the real tokens (a tile of padding only takes the fast path)."""
    fast = tile_flags(k_base, v_base, valid)
    from libtorch_neuronx_lite.nki.nki_hop import nki_kernel_wrapper, wrap_nki

    caller = wrap_nki(_shim())[2]
    return nki_kernel_wrapper(
        kernel_idx=caller.kernel_idx,
        grid=caller.grid,
        backend_config="",
        operand_output_aliases={0: 0, 1: 1},
        args=(k_cache, v_cache, k, v, k_base, v_base, fast),
        arg_names=caller.kernel_arg_names,
        constant_args_key=-1,
    )

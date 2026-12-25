# SPDX-License-Identifier: Apache-2.0
"""The gathered index-key tiles as the FP8 key matrix that the indexer reads.

A tile holds kb keys as [kb / 2 pairs][128][2] E4M3 codes, the two keys of a pair interleaved, then kb fp32 scales. The output
is [keys, 128] codes, one key a row: only the bytes are rearranged. Every key is written with the scale 2^-5
(kv_src_rec.py), so the reader ignores the scales and the caller multiplies the head weights by it, which is exact. Keys
that do not fit that scale are counted when they are written (cp/encoder.py).

The number of tiles is an input. Both programs loop equally often: steps of 128 tiles, of 256 / kb tiles, and single ones.
The keys behind the last valid one are zeroed up to a multiple of 4096, the indexer's tile."""

import nki
import nki.isa as nisa
import nki.language as nl

from deepseek_v41_neuron.gk.kv_convert import _HW, _half, _i32, _steps, _tiles, _times
from deepseek_v41_neuron.pf.kernels.lnc import sync_inputs

U8, BF16, F8, I32 = nl.uint8, nl.bfloat16, nl.float8_e4m3, nl.int32
D = 128
KEY_TILE = 4096  # indexer key tile (zero-fill granule)


def _sb(shape, dtype):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _deint_big(tiles, out8, kb, n, base, bufs, fo):
    """n steps of 128 tiles from tile base (registers): partition p = tile base + 128 i + p."""
    cb, ob = bufs
    hp, R, C = kb // 2, 66 * kb, 64 * kb

    def body(i):
        nisa.dma_copy(dst=cb[0:128, 0:C], src=tiles.ap(pattern=[[R, 128], [1, C]], offset=0,
                                                         scalar_offset=base + i * 128, indirect_dim=0), **_HW)
        c4 = cb.view(U8)[0:128, 0:2 * C].reshape((128, hp, D, 2))
        o4 = ob[0:128, 0:D * kb].reshape((128, hp, 2, D))
        nisa.tensor_copy(dst=o4[0:128, 0:hp, 0, 0:D], src=c4[0:128, 0:hp, 0:D, 0], engine=nisa.vector_engine)
        nisa.tensor_copy(dst=o4[0:128, 0:hp, 1, 0:D], src=c4[0:128, 0:hp, 0:D, 1], engine=nisa.gpsimd_engine)
        nisa.dma_copy(dst=out8.ap(pattern=[[D * kb, 128], [1, D * kb]], offset=0, scalar_offset=base + i * 128,
                                  indirect_dim=0), src=ob.view(fo)[0:128, 0:D * kb], **_HW)

    nl.fori_loop(0, n, body)


def _deint_g(tiles, out8, kb, g, n, base, bufs, fo):
    """n steps of g tiles (g kb / 2 <= 128 partitions, partition = (tile j, pair a)) from tile base."""
    codes, eo = bufs
    hp, R = kb // 2, 66 * kb
    P = g * hp

    def body(i):
        so = base + i * g
        for j in range(g):  # one load a tile (no [tile][pair] 3-D HBM pattern onto the partitions)
            nisa.dma_copy(dst=codes[j * hp:(j + 1) * hp, 0:D],
                          src=tiles.ap(pattern=[[D, hp], [1, D]], offset=j * R, scalar_offset=so, indirect_dim=0),
                          **_HW)
        c8 = codes.view(U8)[0:P, 0:2 * D].reshape((P, D, 2))
        e3 = eo[0:P, 0:2 * D].reshape((P, 2, D))
        nisa.tensor_copy(dst=e3[0:P, 0, 0:D], src=c8[0:P, 0:D, 0], engine=nisa.vector_engine)
        nisa.tensor_copy(dst=e3[0:P, 1, 0:D], src=c8[0:P, 0:D, 1], engine=nisa.gpsimd_engine)
        # partition (j, a) -> key rows so kb + 2 (j hp + a) + {0, 1}: 256 contiguous bytes a partition
        nisa.dma_copy(dst=out8.ap(pattern=[[2 * D, P], [1, 2 * D]], offset=0, scalar_offset=so, indirect_dim=0),
                      src=eo.view(fo)[0:P, 0:2 * D], **_HW)

    nl.fori_loop(0, n, body)


def idx_fp8_body(tiles, lohi, out, kb: int):
    NT, R = tiles.shape
    assert R == 66 * kb and kb in (16, 32), (tiles.shape, kb)
    assert tuple(out.shape) == (NT * kb, D) and out.dtype in (F8, nl.float8_e4m3fn), (out.shape, out.dtype)
    fo = out.dtype  # the SBUF byte tiles are viewed as out's dtype for the stores (no DMA cast)
    assert (NT * kb) % KEY_TILE == 0
    out8 = out.reshape((NT, kb * D))  # one row a tile (scalar offsets in tiles)
    outr = out.reshape((NT * kb, D))
    hp = kb // 2
    G = 128 // hp
    lh = _sb((1, 2), I32)
    nisa.dma_copy(dst=lh, src=lohi)
    prg = nl.program_id(0)
    t0, t1 = _tiles(lh[0:1, 0:1], lh[0:1, 1:2], kb)
    a, b = _half(t0, t1, prg)
    st = _steps(a, b, [7, G.bit_length() - 1])
    big = (_sb((128, 64 * kb), BF16), _sb((128, D * kb), U8))
    small = (_sb((128, D), BF16), _sb((128, 2 * D), U8))
    (n7, b7), (ng, bg), (n1, b1) = st
    _deint_big(tiles, out8, kb, nisa.scalar_load(n7), nisa.scalar_load(b7), big, fo)
    _deint_g(tiles, out8, kb, G, nisa.scalar_load(ng), nisa.scalar_load(bg), small, fo)
    _deint_g(tiles, out8, kb, 1, nisa.scalar_load(n1), nisa.scalar_load(b1), small, fo)
    nisa.core_barrier(out, (0, 1))
    # ---- zero keys [kvalid, ceil(kvalid / 4096) 4096): the partial tile's rows (both programs, identical bytes),
    # then the whole tiles up to the 4096 boundary (split by _half) ----
    zr = _sb((32, kb * D), U8)
    nisa.memset(dst=zr, value=0)
    kv = lh[0:1, 1:2]
    tk = _times(t1, kb)  # first key after the last converted tile
    nz = _i32()
    nisa.tensor_tensor(dst=nz, data1=tk, data2=kv, op=nl.subtract)
    nzr, kvr = nisa.scalar_load(nz), nisa.scalar_load(kv)

    def zrow(i):
        nisa.dma_copy(dst=outr.ap(pattern=[[D, 1], [1, D]], offset=0, scalar_offset=kvr + i, indirect_dim=0),
                      src=zr.view(fo)[0:1, 0:D], **_HW)

    nl.fori_loop(0, nzr, zrow)
    sh = (KEY_TILE // kb).bit_length() - 1
    t4 = _i32()  # ceil(t1 / (4096 / kb)) (4096 / kb)
    nisa.tensor_scalar(dst=t4, data=t1, op0=nl.add, operand0=(KEY_TILE // kb) - 1)
    nisa.tensor_scalar(dst=t4, data=t4, op0=nl.right_shift, operand0=sh)
    nisa.tensor_scalar(dst=t4, data=t4, op0=nl.left_shift, operand0=sh)
    za, zb = _half(t1, t4, prg)
    zn = _i32()
    nisa.tensor_tensor(dst=zn, data1=zb, data2=za, op=nl.subtract)
    znr, zar = nisa.scalar_load(zn), nisa.scalar_load(za)

    def ztile(i):
        nisa.dma_copy(dst=out8.ap(pattern=[[D * kb, 1], [1, D * kb]], offset=0, scalar_offset=zar + i, indirect_dim=0),
                      src=zr.view(fo)[0:1, 0:D * kb], **_HW)

    nl.fori_loop(0, znr, ztile)
    nisa.core_barrier(out, (0, 1))
    return out


@nki.jit
def idx_fp8_into_kernel(tiles, lohi, out, kb: int):
    """tiles bf16-typed [NT, 66 kb] (gathered pair tiles, logical order), lohi int32 [1, 2] = [0, kvalid] (keys),
    out float8_e4m3 [NT kb, 128] (persistent, aliased in place) -> out: keys [0, kvalid) = their e4m3 code bytes
    (key = code * 2^-5), keys [kvalid, 4096-roundup) = 0, rows beyond untouched."""
    sync_inputs(tiles, lohi)
    return idx_fp8_body(tiles, lohi, out, kb)

# SPDX-License-Identifier: Apache-2.0
"""A hand-off's FP8 records in ``kv_stage`` (kvstage.py) -> a slot's caches: bf16 compressed keys and values, and index
keys. The values are exact. One program serves every length: the loops' counts and first rows are inputs.

Compressed rows are written exactly, index keys by whole tiles: a prefix that the slot already holds has the same keys, and
the decode writes the keys past the prompt before it reads them."""
import nki.isa as nisa
import nki.language as nl

from .kvstage import stage_layout

_HW = {"dge_mode": nisa.dge_mode.hwdge}


def _sb(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _i32():
    return _sb((1, 1), nl.int32)


def _half(lo, hi, prg):
    """This core's half of [lo, hi) (SBUF int32 [1, 1] APs) with EQUAL lengths h = ceil((hi - lo) / 2) on both
    cores: core 0 [lo, lo + h), core 1 [hi - h, hi) (one shared row / tile when the length is odd: both write the same
    bytes). A runtime loop whose trip count differs between the two programs hangs the pair."""
    h, t = _i32(), _i32()
    nisa.tensor_tensor(dst=t, data1=hi, data2=lo, op=nl.subtract)
    nisa.tensor_scalar(dst=t, data=t, op0=nl.add, operand0=1)
    nisa.tensor_scalar(dst=h, data=t, op0=nl.right_shift, operand0=1)
    e = _i32()
    if prg == 0:
        nisa.tensor_tensor(dst=e, data1=lo, data2=h, op=nl.add)
        return lo, e
    nisa.tensor_tensor(dst=e, data1=hi, data2=h, op=nl.subtract)
    return e, hi


def _times(x, k):
    t = _i32()
    nisa.tensor_scalar(dst=t, data=x, op0=nl.multiply, operand0=k)
    return t


COMP_R = 8  # rows a partition in the big comp step


def _steps(lo, hi, shifts):
    """[lo, hi) greedily in steps of 2^shift (descending shifts) -> [(count, base)] as SBUF int32 [1, 1] tiles, then
    the remainder (count, base) in single units."""
    out, b, t = [], lo, _i32()
    for sh in shifts:
        r, n, nb = _i32(), _i32(), _i32()
        nisa.tensor_tensor(dst=r, data1=hi, data2=b, op=nl.subtract)
        nisa.tensor_scalar(dst=n, data=r, op0=nl.right_shift, operand0=sh)
        nisa.tensor_scalar(dst=t, data=n, op0=nl.left_shift, operand0=sh)
        nisa.tensor_tensor(dst=nb, data1=b, data2=t, op=nl.add)
        out.append((n, b))
        b = nb
    n = _i32()
    nisa.tensor_tensor(dst=n, data1=hi, data2=b, op=nl.subtract)
    out.append((n, b))
    return out


def _relative(row, base):
    t = _i32()
    nisa.tensor_tensor(dst=t, data1=row, data2=base, op=nl.subtract)
    return t


def _comp_rows(stage, soff: int, cache, row0: int, lo, hi, bufs, base):
    """Rows [lo, hi) of a cache region that starts at ``row0``, from the records at bf16 element ``soff``. Record k of
    the region is row base + k. lo, hi, base: SBUF int32 [1, 1]. Steps of 128 x COMP_R rows, COMP_R consecutive ones a
    partition for contiguous loads and stores, then of 128, 16 and 1."""
    rec, out, r1, o1 = bufs
    R = COMP_R
    plan = [(128 * R, 128, R)]
    plan += [(128, 128, 1), (16, 16, 1)]
    st = _steps(lo, hi, [x.bit_length() - 1 for x, _, _ in plan])
    for (rows, sz, rr), (nt, bt) in zip(plan, st[:-1]):
        n, b, b9 = nisa.scalar_load(nt), nisa.scalar_load(bt), nisa.scalar_load(_times(_relative(bt, base), 9))

        def body(i, sz=sz, rr=rr, rows=rows, b=b, b9=b9):
            nisa.dma_copy(dst=rec[0:sz, 0:288 * rr], src=stage.ap(pattern=[[288 * rr, sz], [1, 288 * rr]], offset=soff,
                                                                   scalar_offset=b9 + i * (9 * rows), indirect_dim=0),
                          **_HW)
            codes = rec.view(nl.float8_e4m3)  # [128, 576 R] bytes
            for r in range(rr):
                nisa.tensor_tensor(dst=out[0:sz, 512 * r:512 * (r + 1)].reshape((sz, 32, 16)),
                                   data1=codes[0:sz, 576 * r:576 * r + 512].reshape((sz, 32, 16)),
                                   data2=rec[0:sz, 288 * r + 256:288 * (r + 1)].reshape((sz, 32, 1)).broadcast(2, 16),
                                   op=nl.multiply)
            nisa.dma_copy(dst=cache.ap(pattern=[[512 * rr, sz], [1, 512 * rr]], offset=row0 * 512,
                                       scalar_offset=b + i * rows, indirect_dim=0), src=out[0:sz, 0:512 * rr], **_HW)

        nl.fori_loop(0, n, body)
    # 1-row tail steps: the row's 32 scale blocks on 32 partitions (16 codes + 1 scale each)
    n1, b1 = st[-1]
    n, b, b9 = nisa.scalar_load(n1), nisa.scalar_load(b1), nisa.scalar_load(_times(_relative(b1, base), 9))

    def body1(i):
        nisa.dma_copy(dst=r1[0:32, 0:8], src=stage.ap(pattern=[[8, 32], [1, 8]], offset=soff, scalar_offset=b9 + i * 9,
                                                      indirect_dim=0), **_HW)
        nisa.dma_copy(dst=r1[0:32, 8:9], src=stage.ap(pattern=[[1, 32], [1, 1]], offset=soff + 256,
                                                      scalar_offset=b9 + i * 9, indirect_dim=0), **_HW)
        sf = _sb((32, 1), nl.float32)
        nisa.tensor_copy(dst=sf, src=r1[0:32, 8:9])
        nisa.tensor_scalar(dst=o1, data=r1.view(nl.float8_e4m3)[0:32, 0:16], op0=nl.multiply, operand0=sf)
        nisa.dma_copy(dst=cache.ap(pattern=[[16, 32], [1, 16]], offset=row0 * 512, scalar_offset=b + i, indirect_dim=0),
                      src=o1, **_HW)

    nl.fori_loop(0, n, body1)


def _idx_tiles(stage, soff: int, cache, tile0: int, t0, t1, kb: int, bufs, bufs_big, region_base):
    """Index tiles [t0, t1) of ``kb`` keys, as _comp_rows. A tile holds the codes of its keys, two keys interleaved, and
    then their fp32 scales. Steps of 128 tiles, then of G tiles with a partition a pair of keys, then single ones."""
    codes, sc, ev, od = bufs
    hp, tr, R = kb // 2, 66 * kb // 32, 66 * kb  # pairs a tile; stage rows / elements a tile
    G = 128 // hp
    plan = [128, G]
    st = _steps(t0, t1, [g.bit_length() - 1 for g in plan])
    (nt, bt), st, plan = st[0], st[1:], plan[1:]
    n, base, bs = nisa.scalar_load(nt), nisa.scalar_load(bt), nisa.scalar_load(_times(_relative(bt, region_base), tr))
    cb, sb, ob = bufs_big
    C = 64 * kb  # code elements a tile (bf16 words)

    def body_big(i):
        nisa.dma_copy(dst=cb[0:128, 0:C], src=stage.ap(pattern=[[R, 128], [1, C]], offset=soff,
                                                        scalar_offset=bs + i * (tr * 128), indirect_dim=0), **_HW)
        nisa.dma_copy(dst=sb[0:128, 0:2 * kb], src=stage.ap(pattern=[[R, 128], [1, 2 * kb]], offset=soff + C,
                                                             scalar_offset=bs + i * (tr * 128), indirect_dim=0),
                      **_HW)
        c4 = cb.view(nl.float8_e4m3)[0:128, 0:2 * C].reshape((128, hp, 128, 2))
        o4 = ob[0:128, 0:128 * kb].reshape((128, hp, 2, 128))
        s3 = sb.view(nl.float32)[0:128, 0:kb].reshape((128, hp, 2))
        for e in range(2):
            nisa.tensor_tensor(dst=o4[0:128, 0:hp, e, 0:128], data1=c4[0:128, 0:hp, 0:128, e],
                               data2=s3[0:128, 0:hp, e:e + 1].broadcast(2, 128), op=nl.multiply)
        nisa.dma_copy(dst=cache.ap(pattern=[[128 * kb, 128], [1, 128 * kb]], offset=tile0 * kb * 128,
                                   scalar_offset=base + i * 128, indirect_dim=0), src=ob[0:128, 0:128 * kb], **_HW)

    nl.fori_loop(0, n, body_big)
    for g, (nt, bt) in zip(plan + [1], st):
        n, base, bs = nisa.scalar_load(nt), nisa.scalar_load(bt), nisa.scalar_load(_times(_relative(bt, region_base), tr))
        P = g * hp

        def body(i, g=g, P=P, base=base, bs=bs):
            so = bs + i * (tr * g)
            for j in range(g):  # one load each a tile (a [tile][pair] 3-D HBM pattern does not lower to 128 partitions)
                nisa.dma_copy(dst=codes[j * hp:(j + 1) * hp, 0:128],
                              src=stage.ap(pattern=[[128, hp], [1, 128]], offset=soff + j * R, scalar_offset=so,
                                           indirect_dim=0), **_HW)
                nisa.dma_copy(dst=sc[j * hp:(j + 1) * hp, 0:4],
                              src=stage.ap(pattern=[[4, hp], [1, 4]], offset=soff + j * R + 64 * kb, scalar_offset=so,
                                           indirect_dim=0), **_HW)
            c8 = codes.view(nl.float8_e4m3).reshape((128, 128, 2))
            s32 = sc.view(nl.float32)  # [128, 2]
            nisa.tensor_scalar(dst=ev[0:P, 0:128], data=c8[0:P, 0:128, 0], op0=nl.multiply, operand0=s32[0:P, 0:1])
            nisa.tensor_scalar(dst=od[0:P, 0:128], data=c8[0:P, 0:128, 1], op0=nl.multiply, operand0=s32[0:P, 1:2])
            for e, t in ((0, ev), (128, od)):
                nisa.dma_copy(dst=cache.ap(pattern=[[256, P], [1, 128]], offset=tile0 * kb * 128 + e,
                                           scalar_offset=base + i * g, indirect_dim=0), src=t[0:P, 0:128], **_HW)

        nl.fori_loop(0, n, body)


def _tiles(lo, hi, kb):
    """[lo // kb, ceil(hi / kb)) as SBUF int32 [1, 1]."""
    sh = {32: 5, 16: 4}[kb]
    t0, t1 = _i32(), _i32()
    nisa.tensor_scalar(dst=t0, data=lo, op0=nl.right_shift, operand0=sh)
    nisa.tensor_scalar(dst=t1, data=hi, op0=nl.add, operand0=kb - 1)
    nisa.tensor_scalar(dst=t1, data=t1, op0=nl.right_shift, operand0=sh)
    return t0, t1


def _comp_bufs():
    return (_sb((128, 288 * COMP_R), nl.bfloat16), _sb((128, 512 * COMP_R), nl.bfloat16), _sb((32, 9), nl.bfloat16),
            _sb((32, 16), nl.bfloat16))


def _idx_bufs():
    # pair a: one 2-byte element (keys 2a, 2a+1) a d; fp32 scales of keys 2a, 2a+1 as 4 bf16 words
    return (_sb((128, 128), nl.bfloat16), _sb((128, 4), nl.bfloat16), _sb((128, 128), nl.bfloat16),
            _sb((128, 128), nl.bfloat16))


def _idx_big_bufs():
    """128 tiles a step: codes [128, 64 kb] bf16 words, scales [128, 2 kb] (kb fp32), keys out [128, 128 kb] (kb 32 max)."""
    return _sb((128, 2048), nl.bfloat16), _sb((128, 64), nl.bfloat16), _sb((128, 4096), nl.bfloat16)


def _stage32(t):
    """The uint8 buffer as bf16 rows of 64 bytes: a run-time offset counts these."""
    n = t.shape[0]
    return t.view(nl.bfloat16).reshape((n // 64, 32))


def kv_convert(kv_stage, comp_r1, comp_r2, idxk_r1, idxk_r2, bounds, context: int, window: int):
    """kv_stage: stage_layout(window) of the positions from w; bounds int32 [1, 8] = [a, b, a // 2, b // 2, w, w // 2,
    w // 32, 0] to convert the rows [a, b) of that window, w a multiple of 16384. The caches of a slot of ``context``
    positions are written in place."""
    half = context // 2
    stage = _stage32(kv_stage)
    first = {name: offset // 2 for name, (offset, _, _) in stage_layout(window)[0].items()}
    comp1 = comp_r1.reshape((context + 1, 512))
    comp2 = comp_r2.reshape((3 * (half + 1), 512))
    keys1 = idxk_r1.reshape((context // 32, 32, 128))
    keys2 = idxk_r2.reshape((3 * half // 16, 16, 128))
    b = _sb((1, 8), nl.int32)
    nisa.dma_copy(dst=b, src=bounds)
    comp_bufs, idx_bufs, big_bufs = _comp_bufs(), _idx_bufs(), _idx_big_bufs()
    prg = nl.program_id(0)
    base1, base2, base_tile = b[0:1, 4:5], b[0:1, 5:6], b[0:1, 6:7]
    rows1 = _half(b[0:1, 0:1], b[0:1, 1:2], prg)
    rows2 = _half(b[0:1, 2:3], b[0:1, 3:4], prg)
    _comp_rows(stage, first["cmp1"], comp1, 0, *rows1, comp_bufs, base1)
    for j in range(3):
        _comp_rows(stage, first[f"cmp2_{j}"], comp2, j * (half + 1), *rows2, comp_bufs, base2)
    tiles = _half(*_tiles(b[0:1, 0:1], b[0:1, 1:2], 32), prg)
    _idx_tiles(stage, first["idx1"], keys1, 0, *tiles, 32, idx_bufs, big_bufs, base_tile)
    tiles = _half(*_tiles(b[0:1, 2:3], b[0:1, 3:4], 16), prg)
    for j in range(3):
        _idx_tiles(stage, first[f"idx2_{j}"], keys2, j * (half // 16), *tiles, 16, idx_bufs, big_bufs, base_tile)
    for t in (comp_r1, comp_r2, idxk_r1, idxk_r2):
        nisa.core_barrier(data=t, cores=(0, 1))
    return comp_r1, comp_r2, idxk_r1, idxk_r2

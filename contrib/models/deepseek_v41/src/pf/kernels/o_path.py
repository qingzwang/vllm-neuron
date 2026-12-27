# SPDX-License-Identifier: Apache-2.0
"""Attention output path of the prefill on the CP rows (NKI, LNC2), on the decode's FP8 weights:

    og[:, g] = bf16(o[:, g] @ wo_a[g])           o [Q, G, 4096] bf16 (this TP rank's heads after the a2a), G = 2
    y = bf16(act_quant(og.flatten) @ wo_b)       [Q, 5120] bf16 (the TP partial; the caller reduce-scatters)

Program g computes group g of all rows, on its half of both weights. The programs then swap halves of their columns and add
them."""
import nki
import nki.isa as nisa
import nki.language as nl

from deepseek_v41_neuron.pf.kernels.actq import _quant_tile
from deepseek_v41_neuron.pf.kernels.linear import (
    STATIC,
    all_tiles,
    column_scales,
    column_tile,
    gemm8,
    gemm8_rows,
    store_columns,
    transpose_tile,
)
from deepseek_v41_neuron.pf.kernels.lnc import sync_inputs

F32, BF16 = nl.float32, nl.bfloat16
_P = 128


def _sb(shape, dtype=F32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


@nki.jit
def o_path_fp8_kernel(o, wa, was, wb, wbs):
    """o [Q, 2 DA] bf16; wa [2 (group), 128, DA / 128, NA] uint8 E4M3 codes, was [2, NA] fp32 column scales; wb [2 (group),
    128, NA / 128, NB] uint8, wbs [2, NB] fp32 -> [Q, NB] bf16. The two groups' fp32 sums are scaled exactly, then added."""
    Q, GD = o.shape
    G, _, KA, NA = wa.shape
    _, _, KB, NB = wb.shape
    DA, half, me = KA * _P, NB // 2, nl.program_id(0)
    every = all_tiles(Q)
    assert G == 2 and GD == G * DA and NA % 1024 == 0 and NB % 1024 == 0 and KB * _P == NA
    sync_inputs(o)
    out = nl.ndarray((Q, NB), dtype=BF16, buffer=nl.shared_hbm, name="o_path8_out")
    nisa.core_barrier(out, (0, 1))
    a, a_scale = column_tile(wa, me, 0, NA, "o8_wa"), column_scales(was, me, 0, NA, "o8_sa")
    b, b_scale = column_tile(wb, me, 0, NB, "o8_wb"), column_scales(wbs, me, 0, NB, "o8_sb")
    for g in range(0, len(every), 2):  # two row tiles at a time: SBUF
        tiles = every[g:g + 2]
        T = len(tiles)
        oT = _sb((_P, T, KA, _P), BF16)
        for ti, (r0, nr) in enumerate(tiles):
            rows = _sb((nr, DA), BF16)
            nisa.dma_copy(dst=rows, src=o.ap(pattern=[[GD, nr], [1, DA]], offset=r0 * GD + me * DA), name=f"o8_o{g}_{ti}", **STATIC)
            transpose_tile(rows, nr, DA, oT[0:_P, ti])
        low = gemm8_rows(oT, a, a_scale, tiles)
        lowT = _sb((_P, T, KB, _P), BF16)
        for ti, (_, nr) in enumerate(tiles):
            y = _sb((nr, NA), BF16)
            for c0 in range(0, NA, 1024):
                nisa.tensor_copy(dst=y[0:nr, c0:c0 + 1024], src=_quant_tile(low[ti][0:nr, c0:c0 + 1024], nr, 1024))
            transpose_tile(y, nr, NA, lowT[0:_P, ti])
        mine, given = [_sb((_P, half)) for _ in tiles], [_sb((_P, half)) for _ in tiles]

        def keep(ti, nr, n0, nw, y):
            side = mine if n0 // half == me else given
            nisa.tensor_copy(dst=side[ti][0:nr, n0 % half:n0 % half + nw], src=y)

        # columns a bank wide do not cross the middle: a half at a time
        for h in range(2):
            gemm8(lowT, b[0:_P, 0:KB, h * half:(h + 1) * half], b_scale[0:_P, h * half:(h + 1) * half], tiles,
                  lambda ti, nr, n0, nw, y, h=h: keep(ti, nr, h * half + n0, nw, y))
        done = [_sb((_P, half), BF16) for _ in tiles]
        for ti, (_, nr) in enumerate(tiles):
            peer = _sb((_P, half))
            nisa.sendrecv(src=given[ti][0:nr], dst=peer[0:nr], send_to_rank=1 - me, recv_from_rank=1 - me)
            nisa.tensor_tensor(dst=peer[0:nr], data1=mine[ti][0:nr], data2=peer[0:nr], op=nl.add)
            nisa.tensor_copy(dst=done[ti][0:nr], src=peer[0:nr])
        store_columns(out, done, tiles, me * half, f"o8_y{g}")
    nisa.core_barrier(out, (0, 1))
    return out

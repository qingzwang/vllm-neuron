# SPDX-License-Identifier: Apache-2.0
"""Attention output path on the CP rows (NKI, LNC2: program p takes rows [p Q/2, (p+1) Q/2)):

    og[:, g] = bf16(o[:, g] @ wo_a[g])           o [Q, G, 4096] bf16 (this TP rank's heads after the a2a), G = 2
    y = bf16(act_quant(og.flatten) @ wo_b)       [Q, 5120] bf16 (the TP partial; the caller reduce-scatters)
(layer.attn_block's o-path). Weight-stationary order: each weight chunk is loaded once per program and used by all
of the program's row tiles (their transposed inputs stay in SBUF).
"""
import nki
import nki.isa as nisa
import nki.language as nl

from deepseek_v41_neuron.pf.kernels.lnc import sync_inputs

from deepseek_v41_neuron.pf.kernels.actq import _quant_tile
from deepseek_v41_neuron.pf.kernels.hc import _entry_sync

F32, BF16 = nl.float32, nl.bfloat16
_P = 128
NW = 512


def _sb(shape, dtype=F32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


@nki.jit
def o_path_fp8_kernel(o, wa, was, wb, wbs):
    """The output projection, on the decode's FP8 weights: o [Q, 2 * DA] bf16; wa [2 (group), 128, DA / 128, NA]
    uint8 e4m3 codes (k-major), was [2, NA] fp32 column scales; wb [2 (K half = group), 128, NA / 128, NB] uint8, wbs
    [2, NB] fp32 -> [Q, NB] bf16. og[:, g] = bf16((o_g @ codes_a[g]) * was[g]); y = bf16(sum_h (act_quant(og)_h @
    codes_b[h]) * wbs[h]) (two fp32 accumulations, each scaled exactly, added in fp32)."""
    from deepseek_v41_neuron.pf.kernels.linear import _scale_tile, _w8_tile

    Q, GD = o.shape
    G, _, KA, NA = wa.shape
    DA = KA * _P
    NB = wb.shape[3]
    KBH = wb.shape[2]
    KB = G * NA
    assert G == 2 and GD == G * DA and Q % 2 == 0 and NA % NW == 0 and NB % NW == 0 and KBH * _P == NA
    half = Q // 2
    pid = nl.program_id(0)
    tiles = [(pid * half + r, min(_P, half - r)) for r in range(0, half, _P)]
    T = len(tiles)
    sync_inputs(o)
    out = nl.ndarray((Q, NB), dtype=BF16, buffer=nl.shared_hbm, name="o_path8_out")
    _entry_sync(out)
    og = _sb((_P, T, KB), BF16)
    for g in range(G):
        oT = _sb((_P, T, KA, _P), BF16)
        for ti, (r0, nr) in enumerate(tiles):
            ot = _sb((_P, DA), BF16)
            nisa.dma_copy(dst=ot[0:nr], src=o.ap(pattern=[[GD, nr], [1, DA]], offset=r0 * GD + g * DA),
                          name=f"o8_o{g}_{ti}")
            for kc in range(KA):
                tp = nl.ndarray((_P, _P), dtype=BF16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp[0:_P, 0:nr], data=ot[0:nr, kc * _P:(kc + 1) * _P])
                nisa.tensor_copy(dst=oT[0:_P, ti, kc, 0:nr], src=tp[0:_P, 0:nr])
        for n0 in range(0, NA, NW):
            ps = [nl.ndarray((_P, NW), dtype=F32, buffer=nl.psum) for _ in tiles]
            for kc in range(KA):
                w8 = _w8_tile(wa, g, kc, n0, NW, KA, NA, f"o8_wa{g}_{n0}_{kc}")
                for ti, (r0, nr) in enumerate(tiles):
                    nisa.nc_matmul(dst=ps[ti][0:nr, 0:NW], stationary=oT[0:_P, ti, kc, 0:nr], moving=w8[0:_P, 0:NW])
            sc = _scale_tile(was, g, NA, n0, NW, _P, f"o8_sa{g}_{n0}")
            for ti, (r0, nr) in enumerate(tiles):
                yf = _sb((_P, NW))
                nisa.tensor_tensor(dst=yf[0:nr], data1=ps[ti][0:nr, 0:NW], data2=sc[0:nr], op=nl.multiply)
                nisa.tensor_copy(dst=og[0:nr, ti, g * NA + n0:g * NA + n0 + NW], src=yf[0:nr])
    KBC = KB // _P
    ogT = _sb((_P, T, KBC, _P), BF16)
    for ti, (r0, nr) in enumerate(tiles):
        for c0 in range(0, KB, 1024):
            piece = _sb((_P, 1024), BF16)
            nisa.tensor_copy(dst=piece[0:nr], src=og[0:nr, ti, c0:c0 + 1024])
            y = _quant_tile(piece, nr, 1024)
            for j in range(1024 // _P):
                kc = (c0 // _P) + j
                tp = nl.ndarray((_P, _P), dtype=BF16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp[0:_P, 0:nr], data=y[0:nr, j * _P:(j + 1) * _P])
                nisa.tensor_copy(dst=ogT[0:_P, ti, kc, 0:nr], src=tp[0:_P, 0:nr])
    for n0 in range(0, NB, NW):
        acc = _sb((_P, T, NW))
        for h in range(G):
            ps = [nl.ndarray((_P, NW), dtype=F32, buffer=nl.psum) for _ in tiles]
            for kh in range(KBH):
                w8 = _w8_tile(wb, h, kh, n0, NW, KBH, NB, f"o8_wb{h}_{n0}_{kh}")
                for ti, (r0, nr) in enumerate(tiles):
                    nisa.nc_matmul(dst=ps[ti][0:nr, 0:NW], stationary=ogT[0:_P, ti, h * KBH + kh, 0:nr],
                                   moving=w8[0:_P, 0:NW])
            sc = _scale_tile(wbs, h, NB, n0, NW, _P, f"o8_sb{h}_{n0}")
            for ti, (r0, nr) in enumerate(tiles):
                if h == 0:
                    nisa.tensor_tensor(dst=acc[0:nr, ti, 0:NW], data1=ps[ti][0:nr, 0:NW], data2=sc[0:nr], op=nl.multiply)
                else:
                    yf = _sb((_P, NW))
                    nisa.tensor_tensor(dst=yf[0:nr], data1=ps[ti][0:nr, 0:NW], data2=sc[0:nr], op=nl.multiply)
                    nisa.tensor_tensor(dst=acc[0:nr, ti, 0:NW], data1=acc[0:nr, ti, 0:NW], data2=yf[0:nr], op=nl.add)
        for ti, (r0, nr) in enumerate(tiles):
            yb = _sb((_P, NW), BF16)
            nisa.tensor_copy(dst=yb[0:nr], src=acc[0:nr, ti, 0:NW])
            nisa.dma_copy(dst=out.ap(pattern=[[NB, nr], [1, NW]], offset=r0 * NB + n0), src=yb[0:nr],
                          name=f"o8_y{n0}_{ti}")
    nisa.core_barrier(out, (0, 1))
    return out

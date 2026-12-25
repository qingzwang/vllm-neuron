# SPDX-License-Identifier: Apache-2.0
"""Row-tile GEMMs of the prefill (NKI, LNC2: program p takes rows [p M/2, (p+1) M/2)), weight-stationary: every
weight chunk [128 k, <=512 n] is loaded once per program and used by all of the program's row tiles (their
transposed, optionally act-quantized inputs stay in SBUF).

linear_kernel          y = act_quant?(x) @ w
shared_mlp_fp8_kernel  y = act_quant(swiglu(x @ w1, x @ w3)) @ w2, for x quantised by the caller
"""
import nki
import nki.isa as nisa
import nki.language as nl

from deepseek_v41_neuron.pf.kernels.actq import _quant_tile
from deepseek_v41_neuron.pf.kernels.lnc import sync_inputs

F32, BF16 = nl.float32, nl.bfloat16
_P = 128
NW = 512


def _sb(shape, dtype=F32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _tiles(M):
    half = M // 2
    pid = nl.program_id(0)
    return [(pid * half + r, min(_P, half - r)) for r in range(0, half, _P)]


def _load_xT(x, tiles, K, quant, tag):
    """x [M, K] bf16 rows of `tiles` -> xT [128 (k), T, K / 128, 128 (row)] bf16 (act_quant first if quant)."""
    T, KT = len(tiles), K // _P
    xT = _sb((_P, T, KT, _P), BF16)
    for ti, (r0, nr) in enumerate(tiles):
        xt = _sb((_P, K), BF16)
        nisa.dma_copy(dst=xt[0:nr], src=x.ap(pattern=[[K, nr], [1, K]], offset=r0 * K), name=f"{tag}_x{ti}")
        if quant:
            KC = 1024 if K % 1024 == 0 else K
            for c0 in range(0, K, KC):
                piece = _sb((_P, KC), BF16)
                nisa.tensor_copy(dst=piece[0:nr], src=xt[0:nr, c0:c0 + KC])
                y = _quant_tile(piece, nr, KC)
                nisa.tensor_copy(dst=xt[0:nr, c0:c0 + KC], src=y[0:nr])
        for kc in range(KT):
            tp = nl.ndarray((_P, _P), dtype=BF16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp[0:_P, 0:nr], data=xt[0:nr, kc * _P:(kc + 1) * _P])
            nisa.tensor_copy(dst=xT[0:_P, ti, kc, 0:nr], src=tp[0:_P, 0:nr])
    return xT


def _gemm(xT, w, tiles, K, N, sink, tag):
    """For each 512-column chunk n0: psum[tile] = x_tile @ w[:, n0:n0+512] (fp32), then sink(ti, n0, nw, psum)."""
    KT = K // _P
    for n0 in range(0, N, NW):
        nw = min(NW, N - n0)
        ps = [nl.ndarray((_P, NW), dtype=F32, buffer=nl.psum) for _ in tiles]
        for kc in range(KT):
            wt = _sb((_P, NW), BF16)
            nisa.dma_copy(dst=wt[0:_P, 0:nw], src=w.ap(pattern=[[N, _P], [1, nw]], offset=kc * _P * N + n0),
                          name=f"{tag}_w{n0}_{kc}")
            for ti, (r0, nr) in enumerate(tiles):
                nisa.nc_matmul(dst=ps[ti][0:nr, 0:nw], stationary=xT[0:_P, ti, kc, 0:nr], moving=wt[0:_P, 0:nw])
        for ti, (r0, nr) in enumerate(tiles):
            sink(ti, r0, nr, n0, nw, ps[ti])


@nki.jit
def linear_kernel(x, w, quant: bool):
    """x [M, K] bf16, w [K, N] bf16 -> [M, N] bf16 (M % 2 == 0, K % 128 == 0; up to 8 row tiles a program)."""
    M, K = x.shape
    N = w.shape[1]
    assert M % 2 == 0 and K % _P == 0 and len(_tiles(M)) <= 8
    sync_inputs(x)
    out = nl.ndarray((M, N), dtype=BF16, buffer=nl.shared_hbm, name="linear_out")
    tiles = _tiles(M)
    xT = _load_xT(x, tiles, K, quant, "ln")

    def sink(ti, r0, nr, n0, nw, ps):
        yb = _sb((_P, NW), BF16)
        nisa.tensor_copy(dst=yb[0:nr, 0:nw], src=ps[0:nr, 0:nw])
        nisa.dma_copy(dst=out.ap(pattern=[[N, nr], [1, nw]], offset=r0 * N + n0), src=yb[0:nr, 0:nw],
                      name=f"ln_y{n0}_{ti}")

    _gemm(xT, w, tiles, K, N, sink, "ln")
    nisa.core_barrier(out, (0, 1))
    return out


# ---- FP8 weights in the decode's layout, read in place
def _scale_tile(s, h, Nh, n0, nw, nr, tag):
    """[nr, nw] fp32 SBUF tile of the column scales s[h, n0:n0 + nw] (s [2, Nh] fp32), the same row on every
    partition (partition-stride-0 load)."""
    sc = _sb((_P, NW))
    nisa.dma_copy(dst=sc[0:nr, 0:nw], src=s.ap(pattern=[[0, nr], [1, nw]], offset=h * Nh + n0), name=tag)
    return sc


def _w8_tile(wq, h, kc, n0, nw, KT, Nh, tag, rows=_P):
    """[128 k, nw] float8_e4m3 tile of k-major codes wq [2, 128, KT, Nh] (uint8): half h, k-chunk kc, columns n0.."""
    wt = _sb((_P, NW), nl.uint8)
    nisa.dma_copy(dst=wt[0:rows, 0:nw], src=wq.ap(pattern=[[KT * Nh, rows], [1, nw]], offset=h * _P * KT * Nh + kc * Nh + n0),
                  name=tag)
    return wt.view(nl.float8_e4m3)


@nki.jit
def linear_fp8_kernel(x, wq, ws, quant: bool):
    """linear_kernel on FP8 weights in the decode's layout: x [M, K] bf16, wq [2, 128, K / 128, N / 2] uint8 (e4m3 codes,
    k-major; output column j = half j // (N / 2)), ws [2, N / 2] fp32 power-of-two column scales -> [M, N] bf16 =
    bf16((act_quant?(x) @ codes) * scale): the PE runs fp8 moving x bf16 stationary, the scale is exact."""
    M, K = x.shape
    _, _, KT, Nh = wq.shape
    N = 2 * Nh
    assert M % 2 == 0 and K == KT * _P and Nh % NW == 0 and len(_tiles(M)) <= 8
    sync_inputs(x)
    out = nl.ndarray((M, N), dtype=BF16, buffer=nl.shared_hbm, name="linear8_out")
    tiles = _tiles(M)
    xT = _load_xT(x, tiles, K, quant, "l8")
    for n0 in range(0, N, NW):
        h, nn = n0 // Nh, n0 % Nh
        ps = [nl.ndarray((_P, NW), dtype=F32, buffer=nl.psum) for _ in tiles]
        for kc in range(KT):
            w8 = _w8_tile(wq, h, kc, nn, NW, KT, Nh, f"l8_w{n0}_{kc}")
            for ti, (r0, nr) in enumerate(tiles):
                nisa.nc_matmul(dst=ps[ti][0:nr, 0:NW], stationary=xT[0:_P, ti, kc, 0:nr], moving=w8[0:_P, 0:NW])
        sc = _scale_tile(ws, h, Nh, nn, NW, _P, f"l8_s{n0}")
        for ti, (r0, nr) in enumerate(tiles):
            yf = _sb((_P, NW))
            nisa.tensor_tensor(dst=yf[0:nr], data1=ps[ti][0:nr, 0:NW], data2=sc[0:nr], op=nl.multiply)
            yb = _sb((_P, NW), BF16)
            nisa.tensor_copy(dst=yb[0:nr], src=yf[0:nr])
            nisa.dma_copy(dst=out.ap(pattern=[[N, nr], [1, NW]], offset=r0 * N + n0), src=yb[0:nr],
                          name=f"l8_y{n0}_{ti}")
    nisa.core_barrier(out, (0, 1))
    return out


def _gemm8(xT, wq, s, tiles, K, N, sink, tag):
    """_gemm on row-major e4m3 codes wq [K, N] (uint8) with power-of-two column scales s [1, N] fp32: sink gets the
    scaled fp32 tile (SBUF) instead of the PSUM tile."""
    KT = K // _P
    for n0 in range(0, N, NW):
        nw = min(NW, N - n0)
        ps = [nl.ndarray((_P, NW), dtype=F32, buffer=nl.psum) for _ in tiles]
        for kc in range(KT):
            wt = _sb((_P, NW), nl.uint8)
            nisa.dma_copy(dst=wt[0:_P, 0:nw], src=wq.ap(pattern=[[N, _P], [1, nw]], offset=kc * _P * N + n0),
                          name=f"{tag}_w{n0}_{kc}")
            w8 = wt.view(nl.float8_e4m3)
            for ti, (r0, nr) in enumerate(tiles):
                nisa.nc_matmul(dst=ps[ti][0:nr, 0:nw], stationary=xT[0:_P, ti, kc, 0:nr], moving=w8[0:_P, 0:nw])
        sc = _scale_tile(s, 0, N, n0, nw, _P, f"{tag}_s{n0}")
        for ti, (r0, nr) in enumerate(tiles):
            yf = _sb((_P, NW))
            nisa.tensor_tensor(dst=yf[0:nr, 0:nw], data1=ps[ti][0:nr, 0:nw], data2=sc[0:nr, 0:nw], op=nl.multiply)
            sink(ti, r0, nr, n0, nw, yf)


@nki.jit
def shared_mlp_fp8_kernel(x, w1q, s1, w3q, s3, w2q, s2, limit: float):
    """shared_mlp_kernel on FP8 weights: w1q / w3q [K, I] uint8 e4m3 codes with column scales s1 / s3
    [1, I] fp32, w2q [I, K] uint8 with s2 [1, K] fp32 (powers of two: the scale is exact)."""
    M, K = x.shape
    I = w1q.shape[1]
    assert M % 2 == 0 and K % _P == 0 and I % 32 == 0 and len(_tiles(M)) <= 8
    sync_inputs(x)
    out = nl.ndarray((M, K), dtype=BF16, buffer=nl.shared_hbm, name="linear_out")
    tiles = _tiles(M)
    T = len(tiles)
    xT = _load_xT(x, tiles, K, False, "s8")
    g = _sb((_P, T, I), BF16)
    u = _sb((_P, T, I), BF16)

    def sink_to(buf):
        def sink(ti, r0, nr, n0, nw, ps):
            nisa.tensor_copy(dst=buf[0:nr, ti, n0:n0 + nw], src=ps[0:nr, 0:nw])
        return sink

    _gemm8(xT, w1q, s1, tiles, K, I, sink_to(g), "s81")
    _gemm8(xT, w3q, s3, tiles, K, I, sink_to(u), "s83")
    IT = -(-I // _P)
    hT = _sb((_P, T, IT, _P), BF16)
    for ti, (r0, nr) in enumerate(tiles):
        gf = _sb((_P, I))
        nisa.tensor_scalar(dst=gf[0:nr], data=g[0:nr, ti, 0:I], op0=nl.minimum, operand0=float(limit))
        sg = _sb((_P, I))
        nisa.activation(dst=sg[0:nr], op=nl.silu, data=gf[0:nr])
        uf = _sb((_P, I))
        nisa.tensor_scalar(dst=uf[0:nr], data=u[0:nr, ti, 0:I], op0=nl.minimum, operand0=float(limit), op1=nl.maximum,
                           operand1=-float(limit))
        nisa.tensor_tensor(dst=sg[0:nr], data1=sg[0:nr], data2=uf[0:nr], op=nl.multiply)
        hb = _sb((_P, I), BF16)
        nisa.tensor_copy(dst=hb[0:nr], src=sg[0:nr])
        hq = _quant_tile(hb, nr, I)
        for it in range(IT):
            ni = min(_P, I - it * _P)
            tp = nl.ndarray((_P, _P), dtype=BF16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp[0:ni, 0:nr], data=hq[0:nr, it * _P:it * _P + ni])
            nisa.tensor_copy(dst=hT[0:ni, ti, it, 0:nr], src=tp[0:ni, 0:nr])
    for n0 in range(0, K, NW):
        ps = [nl.ndarray((_P, NW), dtype=F32, buffer=nl.psum) for _ in tiles]
        for it in range(IT):
            ni = min(_P, I - it * _P)
            wt = _sb((_P, NW), nl.uint8)
            nisa.dma_copy(dst=wt[0:ni], src=w2q.ap(pattern=[[K, ni], [1, NW]], offset=it * _P * K + n0),
                          name=f"s82_w{n0}_{it}")
            w8 = wt.view(nl.float8_e4m3)
            for ti, (r0, nr) in enumerate(tiles):
                nisa.nc_matmul(dst=ps[ti][0:nr, 0:NW], stationary=hT[0:ni, ti, it, 0:nr], moving=w8[0:ni, 0:NW])
        sc = _scale_tile(s2, 0, K, n0, NW, _P, f"s82_s{n0}")
        for ti, (r0, nr) in enumerate(tiles):
            yf = _sb((_P, NW))
            nisa.tensor_tensor(dst=yf[0:nr], data1=ps[ti][0:nr, 0:NW], data2=sc[0:nr], op=nl.multiply)
            yb = _sb((_P, NW), BF16)
            nisa.tensor_copy(dst=yb[0:nr], src=yf[0:nr])
            nisa.dma_copy(dst=out.ap(pattern=[[K, nr], [1, NW]], offset=r0 * K + n0), src=yb[0:nr],
                          name=f"s8_y{n0}_{ti}")
    nisa.core_barrier(out, (0, 1))
    return out

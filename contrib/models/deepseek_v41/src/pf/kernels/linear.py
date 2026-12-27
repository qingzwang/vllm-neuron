# SPDX-License-Identifier: Apache-2.0
"""GEMMs of the prefill (NKI, LNC2). A weight is loaded once a program and used by all of its row tiles, whose transposed,
optionally act-quantized inputs stay in SBUF.

linear_kernel          y = act_quant?(x) @ w, bf16 weights: program p takes rows [p M/2, (p+1) M/2)
linear_fp8_kernel      the same on FP8 weights: a program takes all rows and half of the columns
shared_mlp_fp8_kernel  y = act_quant(swiglu(x @ w1, x @ w3)) @ w2, for x quantized by the caller
"""
import nki
import nki.isa as nisa
import nki.language as nl

from deepseek_v41_neuron.pf.kernels.actq import _quant_tile, load_record_rows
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


# ---- FP8 weights: codes [2, 128, K / 128, N / 2], input 128 k + partition, half of the outputs a program
STATIC = dict(dge_mode=nisa.dge_mode.none)  # descriptors made at compile time: the others would occupy GpSimd
_LOAD_BYTES = 48 * 1024  # of a weight tile, a partition


def all_tiles(M):
    """Row tiles of a kernel whose programs both take all rows, each for its half of the columns: a program then reads
    half of the weights."""
    return [(r, min(_P, M - r)) for r in range(0, M, _P)]


def column_tile(codes, half, n0, nw, name):
    """[128, K / 128, nw] E4M3: columns [n0, n0 + nw) of a half, by one DMA."""
    _, _, KT, Nh = codes.shape
    w = _sb((_P, KT, nw), nl.uint8)
    nisa.dma_copy(dst=w, src=codes.ap(pattern=[[KT * Nh, _P], [Nh, KT], [1, nw]], offset=half * _P * KT * Nh + n0),
                  name=name, **STATIC)
    return w.view(nl.float8_e4m3)


def column_scales(scales, half, n0, nw, name):
    """[128, nw] fp32: the columns' scales, the same row on every partition."""
    sc = _sb((_P, nw))
    nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _P], [1, nw]], offset=half * scales.shape[1] + n0), name=name, **STATIC)
    return sc


def gemm8(xT, w, scale, tiles, sink):
    """x @ w: sink(ti, nr, n0, nw, fp32 [nr, nw]) for each row tile and 512 columns. xT [128, tiles, K / 128, 128]."""
    width = w.shape[2]
    for n0 in range(0, width, NW):
        nw = min(NW, width - n0)
        ps = [nl.ndarray((_P, NW), dtype=F32, buffer=nl.psum) for _ in tiles]
        for kc in range(w.shape[1]):
            for ti, (_, nr) in enumerate(tiles):
                nisa.nc_matmul(dst=ps[ti][0:nr, 0:nw], stationary=xT[0:_P, ti, kc, 0:nr], moving=w[0:_P, kc, n0:n0 + nw])
        for ti, (_, nr) in enumerate(tiles):
            y = _sb((_P, NW))
            nisa.tensor_tensor(dst=y[0:nr, 0:nw], data1=ps[ti][0:nr, 0:nw], data2=scale[0:nr, n0:n0 + nw], op=nl.multiply)
            sink(ti, nr, n0, nw, y[0:nr, 0:nw])


def gemm8_rows(xT, w, scale, tiles):
    """x @ w as bf16 [128, w's columns] for each row tile."""
    rows = [_sb((_P, w.shape[2]), BF16) for _ in tiles]
    gemm8(xT, w, scale, tiles, lambda ti, nr, n0, nw, y: nisa.tensor_copy(dst=rows[ti][0:nr, n0:n0 + nw], src=y))
    return rows


def store_columns(out, rows, tiles, first, name):
    """A program's columns from ``first`` of every row of ``out``."""
    N, width = out.shape[1], rows[0].shape[1]
    for ti, (r0, nr) in enumerate(tiles):
        nisa.dma_copy(dst=out.ap(pattern=[[N, nr], [1, width]], offset=r0 * N + first), src=rows[ti][0:nr],
                      name=f"{name}_{ti}", **STATIC)


def transpose_tile(x, nr, K, dst):
    """bf16 SBUF x [nr, K] -> dst [128, ceil(K / 128), 128]: input 128 k + partition."""
    for kc in range(-(-K // _P)):
        ni = min(_P, K - kc * _P)
        tp = nl.ndarray((_P, _P), dtype=BF16, buffer=nl.psum)
        nisa.nc_transpose(dst=tp[0:ni, 0:nr], data=x[0:nr, kc * _P:kc * _P + ni])
        nisa.tensor_copy(dst=dst[0:ni, kc, 0:nr], src=tp[0:ni, 0:nr])


@nki.jit
def linear_fp8_kernel(x, codes, scales, quant: bool):
    """linear_kernel on FP8 weights: x [M, K] bf16, codes [2, 128, K / 128, N / 2] uint8, scales [2, N / 2] fp32, powers
    of two -> [M, N] bf16. The matmul runs on the codes; the scale of its fp32 sums is exact."""
    M, K = x.shape
    _, _, KT, Nh = codes.shape
    N = 2 * Nh
    me = nl.program_id(0)
    tiles = all_tiles(M)
    assert K == KT * _P and Nh % NW == 0 and len(tiles) <= 8
    sync_inputs(x)
    out = nl.ndarray((M, N), dtype=BF16, buffer=nl.shared_hbm, name="linear8_out")
    nisa.core_barrier(out, (0, 1))
    width = min(Nh, _LOAD_BYTES // KT // NW * NW)
    xT = _load_xT(x, tiles, K, quant, "l8")
    for c0 in range(0, Nh, width):
        cols = min(width, Nh - c0)
        w = column_tile(codes, me, c0, cols, f"l8_w{c0}")
        rows = gemm8_rows(xT, w, column_scales(scales, me, c0, cols, f"l8_s{c0}"), tiles)
        store_columns(out, rows, tiles, me * Nh + c0, f"l8_y{c0}")
    nisa.core_barrier(out, (0, 1))
    return out


@nki.jit
def shared_mlp_fp8_kernel(x, first, rows: int, w1, s1, w3, s3, w2, s2, limit: float):
    """The shared expert on ``rows`` rows, from row ``first`` int32 [1, 1], of the records x (actq.pack_kernel):
    act_quant(swiglu(x @ w1, x @ w3)) @ w2 -> [rows, K] bf16. A program computes half of the intermediates, exchanges them
    and computes half of the outputs. w1, w3 [2, 128, K / 128, I / 2], w2 [2, 128, ceil(I / 128), K / 2] uint8 codes."""
    K, half = w1.shape[2] * _P, w1.shape[3]
    I, IT, Kh = 2 * half, w2.shape[2], w2.shape[3]
    me = nl.program_id(0)
    tiles = all_tiles(rows)
    T = len(tiles)
    assert half % 32 == 0 and I <= IT * _P and T <= 8
    sync_inputs(x, first)
    out = nl.ndarray((rows, K), dtype=BF16, buffer=nl.shared_hbm, name="shared_out")
    nisa.core_barrier(out, (0, 1))
    at = _sb((1, 1), nl.int32)
    nisa.dma_copy(dst=at, src=first)
    w1, s1 = column_tile(w1, me, 0, half, "s8_w1"), column_scales(s1, me, 0, half, "s8_s1")
    w3, s3 = column_tile(w3, me, 0, half, "s8_w3"), column_scales(s3, me, 0, half, "s8_s3")
    w2, s2 = column_tile(w2, me, 0, Kh, "s8_w2"), column_scales(s2, me, 0, Kh, "s8_s2")
    xT = _sb((_P, T, K // _P, _P), BF16)
    for ti, (r0, nr) in enumerate(tiles):
        transpose_tile(load_record_rows(x, nr, K, first=r0, scalar_offset=at), nr, K, xT[0:_P, ti])
    gates, ups = gemm8_rows(xT, w1, s1, tiles), gemm8_rows(xT, w3, s3, tiles)
    hT = _sb((_P, T, IT, _P), BF16)
    nisa.memset(dst=hT, value=0.0)
    for ti, (_, nr) in enumerate(tiles):
        gate, up, product = _sb((_P, half)), _sb((_P, half)), _sb((_P, half), BF16)
        nisa.tensor_scalar(dst=gate[0:nr], data=gates[ti][0:nr], op0=nl.minimum, operand0=float(limit))
        nisa.activation(dst=gate[0:nr], op=nl.silu, data=gate[0:nr])
        nisa.tensor_scalar(dst=up[0:nr], data=ups[ti][0:nr], op0=nl.minimum, operand0=float(limit), op1=nl.maximum,
                           operand1=-float(limit))
        nisa.tensor_tensor(dst=gate[0:nr], data1=gate[0:nr], data2=up[0:nr], op=nl.multiply)
        nisa.tensor_copy(dst=product[0:nr], src=gate[0:nr])
        mine, peer, h = _quant_tile(product, nr, half), _sb((nr, half), BF16), _sb((nr, I), BF16)
        nisa.sendrecv(src=mine, dst=peer, send_to_rank=1 - me, recv_from_rank=1 - me)
        nisa.tensor_copy(dst=h[0:nr, me * half:(me + 1) * half], src=mine)
        nisa.tensor_copy(dst=h[0:nr, (1 - me) * half:(2 - me) * half], src=peer)
        transpose_tile(h, nr, I, hT[0:_P, ti])
    store_columns(out, gemm8_rows(hT, w2, s2, tiles), tiles, me * Kh, "s8_y")
    nisa.core_barrier(out, (0, 1))
    return out

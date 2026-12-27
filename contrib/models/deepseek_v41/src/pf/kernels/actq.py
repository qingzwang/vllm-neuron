# SPDX-License-Identifier: Apache-2.0
"""The reference's FP8 fake quantisation of activations (e4m3fn values, a power-of-two scale for 32 of them) on [M, K] bf16.

As a kernel of its own it cannot be fused into the matmul that follows, which made that matmul 40 times slower. e4m3fn goes to
448, the device's E4M3 to 240: larger values are rounded as 2 * cast(v / 2)."""

import nki
import nki.isa as nisa
import nki.language as nl

from deepseek_v41_neuron.pf.kernels.lnc import sync_inputs

F32, I32 = nl.float32, nl.int32
_P = 128


def _sb(shape, dtype=F32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _quant_tile(xt, rows, K, block=32):
    """bf16 SBUF [rows, K] -> bf16 SBUF [rows, K] fake-quantized."""
    nb = K // block
    xf = _sb((rows, nb, block))
    nisa.tensor_copy(dst=xf.reshape((rows, K)), src=xt[0:rows, 0:K])
    ab = _sb((rows, nb, block))
    nisa.activation(dst=ab, op=nl.abs, data=xf)
    amax = _sb((rows, nb, 1))
    nisa.tensor_reduce(dst=amax, op=nl.maximum, data=ab, axis=2, keepdims=True)
    nisa.tensor_scalar(dst=amax, data=amax, op0=nl.maximum, operand0=1e-4, op1=nl.multiply, operand1=1.0 / 448.0)
    s = _sb((rows, nb, 1))
    nisa.tensor_scalar(dst=s.view(I32), data=amax.view(I32), op0=nl.bitwise_and, operand0=0x7F800000)
    man = _sb((rows, nb, 1), I32)
    nisa.tensor_scalar(dst=man, data=amax.view(I32), op0=nl.bitwise_and, operand0=0x7FFFFF)
    nz = _sb((rows, nb, 1))
    nisa.tensor_scalar(dst=nz, data=man, op0=nl.greater, operand0=0.0, op1=nl.add, operand1=1.0)
    nisa.tensor_tensor(dst=s, data1=s, data2=nz, op=nl.multiply)
    inv = _sb((rows, nb, 1))
    nisa.reciprocal(dst=inv, data=s)
    v = _sb((rows, nb, block))
    nisa.tensor_tensor(dst=v, data1=xf, data2=inv.broadcast(2, block), op=nl.multiply)
    # e4m3fn RNE: |v| < 240 -> cast_e4m3(v); else 2 * cast_e4m3(v / 2)
    lo = _sb((rows, nb, block))
    nisa.tensor_scalar(dst=lo, data=v, op0=nl.minimum, operand0=239.0, op1=nl.maximum, operand1=-239.0)
    q8 = _sb((rows, nb, block), nl.float8_e4m3)
    nisa.tensor_copy(dst=q8, src=lo)
    qlo = _sb((rows, nb, block))
    nisa.tensor_copy(dst=qlo, src=q8)
    hi = _sb((rows, nb, block))
    nisa.tensor_scalar(dst=hi, data=v, op0=nl.multiply, operand0=0.5)
    nisa.tensor_copy(dst=q8, src=hi)
    qhi = _sb((rows, nb, block))
    nisa.tensor_copy(dst=qhi, src=q8)
    nisa.tensor_scalar(dst=qhi, data=qhi, op0=nl.multiply, operand0=2.0)
    m = _sb((rows, nb, block))
    nisa.activation(dst=m, op=nl.abs, data=v)
    nisa.tensor_scalar(dst=m, data=m, op0=nl.less, operand0=240.0)
    nisa.tensor_tensor(dst=qlo, data1=qlo, data2=qhi, op=nl.subtract)
    nisa.tensor_tensor(dst=qlo, data1=qlo, data2=m, op=nl.multiply)
    nisa.tensor_tensor(dst=qlo, data1=qlo, data2=qhi, op=nl.add)
    y = _sb((rows, K), nl.bfloat16)
    nisa.tensor_tensor(dst=y.reshape((rows, nb, block)), data1=qlo, data2=s.broadcast(2, block), op=nl.multiply)
    return y


RECORD_PAD = 64  # bytes after a row's codes: its scale, and the alignment of the next row


def spread_quantized(x):
    """act_quant of this program's half of the rows of x [M, K] bf16, M <= 256, in a tile whose partitions hold pieces of
    rows, so that a few rows still fill it: (tile [rows pieces, K / pieces], rows, pieces)."""
    from deepseek_v41_neuron.pf.kernels.hc import _spread, _spread_dma

    M, K = x.shape
    nr = M // 2
    if M % 2 or nr > _P:
        raise ValueError(f"{M} rows")
    sp = _spread(nr, K)
    size = K // sp
    raw = _sb((nr * sp, size), nl.bfloat16)
    _spread_dma(x, raw, nr, sp, K, size, [1], nl.program_id(0) * nr * K, True, "actq_spread")
    return _quant_tile(raw, nr * sp, size), nr, sp


@nki.jit
def pack_kernel(x):
    """act_quant(x) of x [M, K] bf16 as records [M, K + 64] uint8: a row's K E4M3 codes, then its fp32 scale, the power of
    two above the row's largest value / 240. The values are E4M3 times a power of two a block, so the codes hold them
    exactly, down to E4M3's subnormals. What the experts read: half the bytes to gather, and rows that several experts
    take are quantized once."""
    from deepseek_v41_neuron.pf.kernels.hc import _spread_dma

    M, K = x.shape
    W, me = K + RECORD_PAD, nl.program_id(0)
    out = nl.ndarray((M, W), dtype=nl.uint8, buffer=nl.shared_hbm, name="pack_out")
    sync_inputs(x, out)
    y, nr, sp = spread_quantized(x)
    n = nr * sp
    high, low, largest = _sb((n, 1)), _sb((n, 1)), _sb((n, 1))
    nisa.tensor_reduce(dst=high, op=nl.maximum, data=y, axis=1)
    nisa.tensor_reduce(dst=low, op=nl.minimum, data=y, axis=1)
    nisa.scalar_tensor_tensor(dst=largest, data=low, op0=nl.multiply, operand0=-1.0, op1=nl.maximum, operand1=high)
    # over the pieces of a row: they lie on several partitions, so on one partition for a moment
    line, pieces, scale = nl.ndarray((1, n), dtype=F32, buffer=nl.psum), _sb((1, nr, sp)), _sb((1, nr, 1))
    nisa.nc_transpose(dst=line, data=largest)
    nisa.tensor_copy(dst=pieces.reshape((1, n)), src=line)
    nisa.tensor_reduce(dst=scale, op=nl.maximum, data=pieces, axis=2, keepdims=True)
    nisa.tensor_scalar(dst=scale, data=scale, op0=nl.maximum, operand0=1e-12, op1=nl.multiply, operand1=1 / 240.0)
    nisa.tensor_scalar(dst=scale.view(I32), data=scale.view(I32), op0=nl.bitwise_and, operand0=0x7F800000)
    nisa.tensor_scalar(dst=scale, data=scale, op0=nl.multiply, operand0=2.0)
    inverse, back, factor = _sb((1, nr, 1)), nl.ndarray((n, 1), dtype=F32, buffer=nl.psum), _sb((n, 1))
    nisa.reciprocal(dst=inverse, data=scale)
    nisa.tensor_copy(dst=pieces, src=inverse.broadcast(2, sp))
    nisa.nc_transpose(dst=back, data=pieces.reshape((1, n)))
    nisa.tensor_copy(dst=factor, src=back)
    codes = _sb((n, K // sp), nl.float8_e4m3)
    nisa.tensor_scalar(dst=codes, data=y, op0=nl.multiply, operand0=factor)
    _spread_dma(out, codes.view(nl.uint8), nr, sp, W, K // sp, [1], me * nr * W, False, "pack_codes")
    nisa.dma_copy(dst=out.view(F32).ap(pattern=[[1, 1], [W // 4, nr]], offset=(me * nr * W + K) // 4), src=scale.reshape((1, nr)))
    nisa.core_barrier(out, (0, 1))
    return out


def load_records(x, nr, K, first=0, **at):
    """(codes [nr, K] E4M3, scale [nr, 1] fp32) of ``nr`` records from row ``first`` on; at: ap()'s dynamic offset of the
    rows. A row that the offset skips is zero."""
    W = K + RECORD_PAD
    codes, scale = _sb((nr, K), nl.uint8), _sb((nr, 1))
    skip = dict(oob_mode=nisa.oob_mode.skip) if "vector_offset" in at else {}
    if skip:
        nisa.memset(dst=codes, value=0)
        nisa.memset(dst=scale, value=0.0)
    nisa.dma_copy(dst=codes, src=x.ap(pattern=[[W, nr], [1, K]], offset=first * W, indirect_dim=0, **at), **skip)
    nisa.dma_copy(dst=scale, src=x.view(F32).ap(pattern=[[W // 4, nr], [1, 1]], offset=(first * W + K) // 4, indirect_dim=0,
                                                **at), **skip)
    return codes.view(nl.float8_e4m3), scale


def load_record_rows(x, nr, K, first=0, **at):
    """The records' values, bf16 [nr, K]."""
    codes, scale = load_records(x, nr, K, first, **at)
    rows = _sb((nr, K), nl.bfloat16)
    nisa.tensor_scalar(dst=rows, data=codes, op0=nl.multiply, operand0=scale)
    return rows


@nki.jit
def act_quant_kernel(x):
    """x [M, K] bf16 (M % 256 == 0, K % 32 == 0) -> act_quant(x) [M, K] bf16; LNC2: program p takes rows
    [p M/2, (p+1) M/2)."""
    M, K = x.shape
    out = nl.ndarray((M, K), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="actq_out")
    sync_inputs(x)
    pid = nl.program_id(0)
    half = M // 2
    KC = 1024 if K % 1024 == 0 else K  # K chunk (whole 32-blocks; bounds the fp32 SBUF temporaries)
    assert KC <= 2048
    for i in range(half // _P):
        r0 = pid * half + i * _P
        for k0 in range(0, K, KC):
            xt = _sb((_P, KC), nl.bfloat16)
            nisa.dma_copy(dst=xt, src=x.ap(pattern=[[K, _P], [1, KC]], offset=r0 * K + k0))
            y = _quant_tile(xt, _P, KC)
            nisa.dma_copy(dst=out.ap(pattern=[[K, _P], [1, KC]], offset=r0 * K + k0), src=y)
    nisa.core_barrier(out, (0, 1))  # LNC2 consumers may split rows differently from the programs
    return out

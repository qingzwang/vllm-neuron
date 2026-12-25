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

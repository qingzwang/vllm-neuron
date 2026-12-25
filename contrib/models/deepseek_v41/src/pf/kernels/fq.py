# SPDX-License-Identifier: Apache-2.0
"""Fake quantization helpers for NKI kernels (SBUF tiles), bit-exact with pf/quant.py.

fp4_tile(xt, rows, K): quant.fp4_fq (e2m1, ue8m0 block-32 scales) of bf16 xt[0:rows, 0:K] -> new bf16 tile.
  s = 2^floor(log2 amax) * (1/4 if mantissa(amax) <= 1.5 else 1/2) (amax >= 6 * 2^-126), v = clamp(x / s, -6, 6),
  q = RNE of v on the e2m1 grid (|v| < 1: step 0.5; [1, 2): 0.5; [2, 4): 1; [4, 6]: 2) = rne(v / p * 2) * p / 2 with
  p = 2^floor(log2 max(|v|, 1)); y = q s. RNE by the fp32 magic constant 1.5 * 2^23 (exact for |t| < 2^22).
"""
import nki.isa as nisa
import nki.language as nl

F32, I32, BF16 = nl.float32, nl.int32, nl.bfloat16
_EXP, _MANT = 0x7F800000, 0x7FFFFF
MAGIC = 12582912.0  # 1.5 * 2^23


def _sb(shape, dtype=F32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _pow2(dst, src):
    """dst (fp32 view) = 2^floor(log2 |src|) from the exponent bits of fp32 src."""
    nisa.tensor_scalar(dst=dst.view(I32), data=src.view(I32), op0=nl.bitwise_and, operand0=_EXP)


def rne(dst, src):
    """dst = round-half-even(src) for |src| < 2^22 (fp32)."""
    nisa.tensor_scalar(dst=dst, data=src, op0=nl.add, operand0=MAGIC)
    nisa.tensor_scalar(dst=dst, data=dst, op0=nl.add, operand0=-MAGIC)


def fp4_tile(xt, rows, K, block=32):
    nb = K // block
    xf = _sb((rows, nb, block))
    nisa.tensor_copy(dst=xf.reshape((rows, K)), src=xt[0:rows, 0:K])
    ab = _sb((rows, nb, block))
    nisa.activation(dst=ab, op=nl.abs, data=xf)
    amax = _sb((rows, nb, 1))
    nisa.tensor_reduce(dst=amax, op=nl.maximum, data=ab, axis=2, keepdims=True)
    nisa.tensor_scalar(dst=amax, data=amax, op0=nl.maximum, operand0=6.0 * 2.0 ** -126)
    s = _sb((rows, nb, 1))
    _pow2(s, amax)
    man = _sb((rows, nb, 1), I32)
    nisa.tensor_scalar(dst=man, data=amax.view(I32), op0=nl.bitwise_and, operand0=_MANT)
    fac = _sb((rows, nb, 1))  # mantissa <= 0x400000 (m <= 1.5) -> 1/4, else 1/2: 0.5 - 0.25 [man <= 0x400000]
    nisa.tensor_scalar(dst=fac, data=man, op0=nl.less_equal, operand0=float(0x400000), op1=nl.multiply,
                       operand1=-0.25)
    nisa.tensor_scalar(dst=fac, data=fac, op0=nl.add, operand0=0.5)
    nisa.tensor_tensor(dst=s, data1=s, data2=fac, op=nl.multiply)
    inv = _sb((rows, nb, 1))
    nisa.reciprocal(dst=inv, data=s)  # exact: s is a power of two
    v = _sb((rows, nb, block))
    nisa.tensor_tensor(dst=v, data1=xf, data2=inv.broadcast(2, block), op=nl.multiply)
    nisa.tensor_scalar(dst=v, data=v, op0=nl.minimum, operand0=6.0, op1=nl.maximum, operand1=-6.0)
    a = _sb((rows, nb, block))
    nisa.activation(dst=a, op=nl.abs, data=v)
    nisa.tensor_scalar(dst=a, data=a, op0=nl.maximum, operand0=1.0)
    p = _sb((rows, nb, block))
    _pow2(p, a)
    ip = _sb((rows, nb, block))
    nisa.reciprocal(dst=ip, data=p)
    t = _sb((rows, nb, block))
    nisa.tensor_tensor(dst=t, data1=v, data2=ip, op=nl.multiply)
    nisa.tensor_scalar(dst=t, data=t, op0=nl.multiply, operand0=2.0)
    rne(t, t)
    nisa.tensor_tensor(dst=t, data1=t, data2=p, op=nl.multiply)
    nisa.tensor_scalar(dst=t, data=t, op0=nl.multiply, operand0=0.5)
    y = _sb((rows, K), BF16)
    nisa.tensor_tensor(dst=y.reshape((rows, nb, block)), data1=t, data2=s.broadcast(2, block), op=nl.multiply)
    return y

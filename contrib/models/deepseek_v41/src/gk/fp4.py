# SPDX-License-Identifier: Apache-2.0
"""Routed experts in the checkpoint's FP4 (e2m1 codes, a power-of-two scale per 32 inputs) as records that GpSimd's
TensorDequantize instruction expands to FP8 (e5m2) with the scales applied.

A record is 20 bytes: 4 scale bytes, then 16 bytes of codes, for 8 inputs (r) x 4 outputs (b):

    scale byte b     4 * exponent of the outputs' block (added to the e5m2 byte: its exponent starts at bit 2)
    code byte i, b   the checkpoint's own byte: input 2 i in the low nibble, input 2 i + 1 in the high one

It expands to 8 words of 4 bytes, [r][b]. The expanded tiles stay in that order (writing them with a stride costs GpSimd a
third of its speed), and the matmuls read them with a stride: weights(tile)[partition][quad][r][b].

A chip holds 24 experts and each of its ranks (q) a quarter of their intermediate columns, 576, split again between the
two programs (p) of the rank for gate/up. Every partition holds whole groups of 8 inputs, so nothing is padded:

    gate_up [24, 2, 128, 5, 2880 bytes]   [expert, p, partition, a]: inputs 8 (128 a + partition) + r;
                                          columns: gate of the intermediates 288 p + [0, 288), then up
    down    [24, 2, 72, 12800 bytes]      [expert, lane, g]: intermediates 8 g + r; columns: outputs 2560 lane + [0, 2560)
"""

import nki.isa as nisa
import nki.language as nl
from nki.compiler._builtins import get_backend
from nki.experimental._sync_type import sync_type
from nki.language.tensor import tensor_ap_view

P, H, EXPERTS, WIDTH = 128, 5120, 24, 576
LANE, HALF = H // 2, WIDTH // 2
GROUPS = WIDTH // 8  # of 8 intermediates
INPUT_TILES = H // (8 * P)
GATE_UP_WORDS, DOWN_WORDS = 2 * HALF // 4 * 5, LANE // 4 * 5  # uint32 words of a partition's records
GATE_UP_SHAPE = (EXPERTS, 2, P, INPUT_TILES, 4 * GATE_UP_WORDS)
DOWN_SHAPE = (EXPERTS, 2, GROUPS, 4 * DOWN_WORDS)
LOAD = dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)  # software descriptors would occupy GpSimd
WEIGHT = nl.float8_e5m2


# ---- host ----------------------------------------------------------------------------------------------------


def pack_expert(get, prefix: str, q: int, gate_up, down) -> None:
    """Expert ``prefix`` of the checkpoint into rank-quarter q's records. get(name) -> tensor; gate_up [2, 128, 5, 2880]
    and down [2, 72, 12800]: uint8 torch tensors to fill."""
    import torch

    def scale_bytes(name):
        exponent = get(f"{prefix}{name}.scale").view(torch.uint8).to(torch.int16) - 127
        if int(exponent.min()) < -13 or int(exponent.max()) > 12:  # code * 2^exponent must be a normal e5m2 value
            raise ValueError(f"{prefix}{name}: block exponents {int(exponent.min())} .. {int(exponent.max())}")
        return (4 * exponent).bitwise_and(255).to(torch.uint8)

    gate_up = gate_up.view(2, P, INPUT_TILES, 2, HALF // 4, 5, 4)
    for k, name in enumerate(("w1", "w3")):
        codes = get(f"{prefix}{name}.weight").view(torch.uint8)
        scales = scale_bytes(name)
        for p in range(2):
            rows = slice(q * WIDTH + p * HALF, q * WIDTH + (p + 1) * HALF)
            gate_up[p, :, :, k, :, 1:] = codes[rows].reshape(-1, 4, INPUT_TILES, P, 4).permute(3, 2, 0, 4, 1)
            blocks = scales[rows].repeat_interleave(4, dim=1)  # a block of 32 inputs: 4 groups
            gate_up[p, :, :, k, :, 0] = blocks.reshape(-1, 4, INPUT_TILES, P).permute(3, 2, 0, 1)
    codes = get(f"{prefix}w2.weight").view(torch.uint8)[:, q * WIDTH // 2 : (q + 1) * WIDTH // 2]
    scales = scale_bytes("w2")[:, q * WIDTH // 32 : (q + 1) * WIDTH // 32]
    down = down.view(2, GROUPS, LANE // 4, 5, 4)
    down[:, :, :, 1:] = codes.reshape(2, LANE // 4, 4, GROUPS, 4).permute(0, 3, 1, 4, 2)
    down[:, :, :, 0] = scales.repeat_interleave(4, dim=1).reshape(2, LANE // 4, 4, GROUPS).permute(0, 3, 1, 2)


# ---- kernel --------------------------------------------------------------------------------------------------


def tile(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def expand(dst, src, name: str) -> None:
    """Expand records: src uint32 [p, 5 n], dst uint32 [p, n, 8]. name: unique in the kernel.

    nki.experimental.dequantize("E2M1ToE5M2", group_size=8) with the name passed on: its fixed one allows a single call a
    kernel."""
    partitions = src.shape[0]
    asm = (
        "7B_10_00_00_{events:NEURON_ISA_TBP_EVENTS:DATAPATH}_{srcs[0]:NEURON_ISA_TPB_TENSOR3D}_00_00_00_00_"
        f"09_09_{partitions:02X}_01_08_00_00_00_00_00_00_00_"
        "{dsts[0]:NEURON_ISA_TPB_TENSOR3D}_00_00_00_00"
    )
    get_backend().inline_asm_bytes(
        asm_bytes=asm, sync_type=sync_type.datapath, engine=nisa.engine.gpsimd, latency_ns=100,
        mem_reads=[tensor_ap_view(src)], mem_writes=[tensor_ap_view(dst)], scalars=[], callee_attrs="",
        simulate_fn=None, name=name)


def words(weights):
    """An expanded tile [p, 8, C] as expand()'s destination [p, C / 4, 8]."""
    p, _, columns = weights.shape
    return weights.view(nl.uint32).reshape((p, columns // 4, 8))


def row(weights, r: int, start: int, stop: int):
    """Input r of every group x columns [start, stop) of an expanded tile, for a matmul's moving operand."""
    p, _, columns = weights.shape
    return weights.reshape((p, columns // 4, 8, 4)).select(dim=2, index=r)[0:p, start // 4 : stop // 4, 0:4]


def row_pair(weights, r: int, start: int, stop: int):
    """Inputs r and r + 4 (16 bytes apart, as double_row needs) x columns [start, stop)."""
    p, _, columns = weights.shape
    view = weights.reshape((p, columns // 4, 2, 4, 4)).permute((0, 3, 2, 1, 4)).select(dim=1, index=r)
    return view[0:p, 0:2, start // 4 : stop // 4, 0:4]


def identity():
    """[128, 128] FP8 identity."""
    column, partition, equal = tile((P, P)), tile((P, 1)), tile((P, P))
    nisa.iota(dst=column, pattern=[[1, P]], offset=0, channel_multiplier=0)
    nisa.iota(dst=partition, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=equal, data=column, op0=nl.equal, operand0=partition)
    out = tile((P, P), nl.float8_e4m3)
    nisa.tensor_copy(dst=out, src=equal)
    return out


def input_major(rows, unit):
    """FP8 rows [T, 5120] -> [128, 40, T]: input 8 (128 a + p) + r at [p, 8 a + r], the order of the gate/up records."""
    T = rows.shape[0]
    source = rows.reshape((T, INPUT_TILES, P, 8))
    out = tile((P, 8 * INPUT_TILES, T), nl.float8_e4m3)
    for a in range(INPUT_TILES):
        turned = nl.ndarray((P, 8, T), dtype=nl.float32, buffer=nl.psum)
        for r in range(8):
            nisa.nc_matmul(dst=turned[0:P, r, 0:T],
                           stationary=source.select(dim=1, index=a).select(dim=2, index=r),
                           moving=unit[0:T, 0:T])
        nisa.tensor_copy(dst=out[0:P, 8 * a : 8 * a + 8, 0:T], src=turned)
    return out


def gate_up_sums(xq, weights):
    """Raw [T, 288] PSUM sums (gate, up). xq: input_major(); weights(a): the expanded [128, 8, 576] tile of inputs a."""
    T = xq.shape[2]
    banks = [nl.ndarray((T, HALF), dtype=nl.float32, buffer=nl.psum) for _ in range(2)]
    for a in range(INPUT_TILES):
        w = weights(a)
        for r in range(4):
            stationary = xq[0:P, 8 * a : 8 * a + 8, 0:T].reshape((P, 2, 4, T)).select(dim=2, index=r)
            for c, bank in enumerate(banks):
                nisa.nc_matmul(dst=bank, stationary=stationary, moving=row_pair(w, r, c * HALF, (c + 1) * HALF),
                               perf_mode=nisa.matmul_perf_mode.double_row, accumulate=a + r > 0)
    return banks


def unscaled(banks, x_scale):
    """[T, 288] fp32 SBUF gate and up from their raw sums."""
    out = []
    for bank in banks:
        out.append(tile((x_scale.shape[0], HALF)))
        nisa.activation(dst=out[-1], data=bank, op=nl.copy, scale=x_scale)
    return out


def gated(gate, up, weight, limit: float) -> None:
    """up := SiLU(min(gate, limit)) * clamp(up) * weight; gate is overwritten."""
    nisa.tensor_scalar(dst=gate, data=gate, op0=nl.minimum, operand0=limit)
    nisa.activation(dst=gate, op=nl.silu, data=gate, scale=1.0)
    nisa.tensor_scalar(dst=up, data=up, op0=nl.minimum, operand0=limit, op1=nl.maximum, operand1=-limit)
    nisa.scalar_tensor_tensor(dst=up, data=gate, op0=nl.multiply, operand0=weight, op1=nl.multiply, operand1=up)

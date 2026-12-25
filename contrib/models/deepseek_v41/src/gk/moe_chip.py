# SPDX-License-Identifier: Apache-2.0
"""Routed experts of the decode MoE layer on chip-sliced weights (EP16 x TP4), active experts only.

A chip owns 24 experts and each of its 4 ranks a quarter of every expert's intermediate columns (576 of 2304), the
layout of the prefill's EP16 form. select() orders the chip's experts on the device, those a live row routes to first.
expert_rows() evaluates the first ``slots`` of them in a static loop and any further active ones in a loop whose trip
count is known at run time, so no routed expert is dropped; the others are neither loaded nor computed. The ranks'
partial rows sum to the routed output in the layer's reduce-scatter, as for whole experts.

The weights are the checkpoint's FP4 codes, expanded on the device (fp4.py). Per expert and program:

    gate/up, all inputs x half of the rank's intermediates (W4A8, double_row)   -> 2 x [T, 288]
    clamps, SiLU(gate) * up * routing weight; exchanged with the peer            -> [T, 576]
    down to the program's half of the outputs (W4A16)                                -> accumulated in PSUM over the experts

The next expert's gate/up is emitted before the rest of the current one, so that the exchange and the vector work overlap
it."""

import nki.isa as nisa
import nki.language as nl

from deepseek_v41_neuron.gk import fp4
from deepseek_v41_neuron.gk.nk import div_ceil, unique_name

P, H, WIDTH, EXPERTS = fp4.P, fp4.H, fp4.WIDTH, fp4.EXPERTS
LANE = fp4.LANE
_DOWN_CHUNK = 512  # PSUM columns: 5 banks
_WIDE, _RING = 8, 2  # tiles kept: expanded gate/up (5 an expert), the others
_DOWN_PARTS = 4


def _sb(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def select(affinities, live, first, column: int = 0):
    """Order the chip's experts, the active ones first, from the gathered routing weights.

    affinities [T, W] in HBM with the E experts' weights from ``column``, live [T, 1] fp32 SBUF (1: the row carries a token), first [1, 1] int32 SBUF: the chip's
    first expert. Every rank of a chip computes the same order from the same rows. Returns a dict of SBUF tiles:
    ``ids`` [1, 24] int32 and ``weights`` [T, 24] fp32 by position, ``count`` [1, 1] int32 active experts, and
    ``position`` [24, 1], ``turned`` [24, T], ``index`` [24, 1] fp32 for the run-time loop."""
    T, W = affinities.shape
    C = EXPERTS
    raw, weights = _sb((T, C), affinities.dtype), _sb((T, C))
    nisa.dma_copy(dst=raw, src=affinities.ap(pattern=[[W, T], [1, C]], offset=column, scalar_offset=first, indirect_dim=1))
    nisa.tensor_scalar(dst=weights, data=raw, op0=nl.multiply, operand0=live)
    return order(weights)


def order(weights):
    """select() from the routing weights [T, 24] fp32 SBUF of the rows that count."""
    T, C = weights.shape
    ps = nl.ndarray((C, T), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=ps, data=weights)
    turned, largest, active = _sb((C, T)), _sb((C, 1)), _sb((C, 1))
    nisa.tensor_copy(dst=turned, src=ps)
    nisa.tensor_reduce(dst=largest, op=nl.maximum, data=turned, axis=1)
    nisa.tensor_scalar(dst=active, data=largest, op0=nl.greater, operand0=0.0)
    column, index, before, ones = _sb((C, C)), _sb((C, 1)), _sb((C, C)), _sb((C, C))
    nisa.iota(dst=column, pattern=[[1, C]], offset=0, channel_multiplier=0)
    nisa.iota(dst=index, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=before, data=column, op0=nl.greater, operand0=index)  # [e', e]: e' < e
    nisa.memset(dst=ones, value=1.0)
    lower, total = (nl.ndarray((C, 1), dtype=nl.float32, buffer=nl.psum) for _ in range(2))
    nisa.nc_matmul(dst=lower, stationary=before, moving=active)  # active experts before e
    nisa.nc_matmul(dst=total, stationary=ones, moving=active)
    lower_sb, total_sb, position, rest = _sb((C, 1)), _sb((C, 1)), _sb((C, 1)), _sb((C, 1))
    nisa.tensor_copy(dst=lower_sb, src=lower)
    nisa.tensor_copy(dst=total_sb, src=total)
    # active: lower; else total + e - lower = lower + (1 - active) * (total + e - 2 lower)
    nisa.tensor_tensor(dst=rest, data1=total_sb, data2=index, op=nl.add)
    nisa.scalar_tensor_tensor(dst=rest, data=lower_sb, op0=nl.multiply, operand0=-2.0, op1=nl.add, operand1=rest)
    nisa.tensor_scalar(dst=active, data=active, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
    nisa.tensor_tensor(dst=rest, data1=rest, data2=active, op=nl.multiply)
    nisa.tensor_tensor(dst=position, data1=lower_sb, data2=rest, op=nl.add)
    ids, by_position = _pick(turned, index, position, column)
    count = _sb((1, 1), nl.int32)
    nisa.tensor_copy(dst=count, src=total_sb[0:1, 0:1])
    return dict(ids=ids, weights=by_position, count=count, position=position, turned=turned, index=index)


def _pick(turned, index, position, wanted):
    """The expert at each wanted position (wanted [24, n] fp32, the same on every partition): ids [1, n] int32 and
    routing weights [T, n] fp32."""
    C, T, n = turned.shape[0], turned.shape[1], wanted.shape[1]
    hot = _sb((C, n))
    nisa.tensor_scalar(dst=hot, data=wanted, op0=nl.equal, operand0=position)
    weight_ps = nl.ndarray((T, n), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=weight_ps, stationary=turned, moving=hot)
    id_ps = nl.ndarray((1, n), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=id_ps, stationary=index, moving=hot)
    ids, weights = _sb((1, n), nl.int32), _sb((T, n))
    nisa.tensor_copy(dst=ids, src=id_ps)
    nisa.tensor_copy(dst=weights, src=weight_ps)
    return ids, weights


def expert_rows(xq, x_scale, gate_up, down, chosen, slots: int, limit: float, on_expert=None, quantize=None):
    """This program's ``[T, H / 2]`` bf16 SBUF half of the summed, routing-weighted outputs of the active experts.

    xq [128, 40, T] FP8 (fp4.input_major) and x_scale [T, 1] fp32 SBUF: the rows, all inputs with one scale a row; gate_up,
    down: fp4.GATE_UP_SHAPE / DOWN_SHAPE uint8 in HBM; chosen: select()'s result; slots: the experts of the static loop;
    on_expert: called before each expert of the static loop is emitted (background work); quantize: called on an expert's
    gated products [T, 288] fp32, in place."""
    T = xq.shape[2]
    if on_expert is None:
        on_expert = lambda: None  # noqa: E731
    rings = _Rings()
    weights = chosen["weights"]
    totals = _banks(T)
    _evaluate(xq, x_scale, gate_up, down, chosen["ids"], weights, slots, limit, totals, rings, on_expert,
              quantize)
    if slots < EXPERTS:
        sums = _sb((T, LANE))
        for c, total in enumerate(totals):
            nisa.tensor_copy(dst=sums[0:T, c * _DOWN_CHUNK : (c + 1) * _DOWN_CHUNK], src=total)
        further = _sb((1, 1), nl.int32)
        nisa.tensor_scalar(dst=further, data=chosen["count"], op0=nl.add, operand0=-float(slots), op1=nl.maximum,
                           operand1=0.0)
        trips = nisa.register_alloc()
        nisa.register_load(trips, further)
        wanted = _sb((EXPERTS, 1))
        nisa.memset(dst=wanted, value=float(slots))

        def trip(_):
            ids, late = _pick(chosen["turned"], chosen["index"], chosen["position"], wanted)
            banks = _banks(T)
            _evaluate(xq, x_scale, gate_up, down, ids, late, 1, limit, banks, rings, lambda: None, quantize)
            for c, bank in enumerate(banks):
                part = sums[0:T, c * _DOWN_CHUNK : (c + 1) * _DOWN_CHUNK]
                nisa.tensor_tensor(dst=part, data1=part, data2=bank, op=nl.add)
            nisa.tensor_scalar(dst=wanted, data=wanted, op0=nl.add, operand0=1.0)

        nl.fori_loop(0, trips, trip)
        totals = [sums[0:T, c * _DOWN_CHUNK : (c + 1) * _DOWN_CHUNK] for c in range(len(totals))]
    out = _sb((T, LANE), nl.bfloat16)
    for c, total in enumerate(totals):
        part = out[0:T, c * _DOWN_CHUNK : (c + 1) * _DOWN_CHUNK]
        nisa.tensor_copy(dst=part, src=total)
    return out


class _Rings:
    """The weight tiles, reused in turn: expanded gate/up and down tiles and the records they come from."""

    def __init__(self):
        self.gate_up = [_sb((P, 8, 2 * fp4.HALF), fp4.WEIGHT) for _ in range(_WIDE)]
        self.gate_up_records = [_sb((P, fp4.INPUT_TILES, fp4.GATE_UP_WORDS), nl.uint32) for _ in range(_RING)]
        self.down = [_sb((P, 8, LANE), fp4.WEIGHT) for _ in range(_RING)]
        self.down_records = [_sb((P, fp4.DOWN_WORDS), nl.uint32) for _ in range(_RING)]


def _banks(T):
    return [nl.ndarray((T, _DOWN_CHUNK), dtype=nl.float32, buffer=nl.psum) for _ in range(LANE // _DOWN_CHUNK)]


def _evaluate(xq, x_scale, gate_up, down, ids, weights, n: int, limit: float, totals, rings, on_expert, quantize):
    """The outputs of the n experts ``ids`` [1, n], added up in the PSUM banks ``totals``.

    The experts' groups of 8 intermediates (72 each) follow each other over the partitions of the down tiles, so that a
    tile holds parts of up to three experts and the loads, the expansion and the matmuls use every partition."""
    T = xq.shape[2]
    me = nl.program_id(0)
    G = fp4.GROUPS
    gate_up, down = gate_up.view(nl.uint32), down.view(nl.uint32)
    tiles = div_ceil(n * G, P)
    products = _sb((T, n * G, 8), nl.bfloat16)  # gated products, [row, group, intermediate]
    loaded = opened = down_loaded = turned = 0

    def filled(t):  # partitions of down tile t
        return min(P, n * G - t * P)

    def load_gate_up(upto):
        nonlocal loaded
        while loaded < min(upto, n):
            nisa.dma_copy(dst=rings.gate_up_records[loaded % _RING],
                          src=gate_up.ap(pattern=[[fp4.INPUT_TILES * fp4.GATE_UP_WORDS, P],
                                                  [fp4.GATE_UP_WORDS, fp4.INPUT_TILES], [1, fp4.GATE_UP_WORDS]],
                                         offset=me * P * fp4.INPUT_TILES * fp4.GATE_UP_WORDS,
                                         scalar_offset=ids[0:1, loaded : loaded + 1], indirect_dim=0), **fp4.LOAD)
            loaded += 1

    def open_gate_up(upto):
        nonlocal opened
        while opened < min(upto, fp4.INPUT_TILES * n):
            e, a = divmod(opened, fp4.INPUT_TILES)
            load_gate_up(e + 1)
            fp4.expand(fp4.words(rings.gate_up[opened % _WIDE]),
                       rings.gate_up_records[e % _RING][0:P, a, 0 : fp4.GATE_UP_WORDS], unique_name("fp4_gate_up"))
            opened += 1

    def open_down(t):
        m, quads = filled(t), LANE // 4
        step = quads // _DOWN_PARTS  # shorter instructions: the gate/up expansions get in between
        for q in range(0, quads, step):
            fp4.expand(fp4.words(rings.down[t % _RING])[0:m, q : q + step, 0:8],
                       rings.down_records[t % _RING][0:m, 5 * q : 5 * (q + step)], unique_name("fp4_down"))

    def load_down(upto):
        nonlocal down_loaded
        while down_loaded < min(upto, n):
            e = down_loaded
            a, end = e * G, (e + 1) * G
            while a < end:
                t = a // P
                b = min(end, (t + 1) * P)
                nisa.dma_copy(dst=rings.down_records[t % _RING][a - t * P : b - t * P, 0 : fp4.DOWN_WORDS],
                              src=down.ap(pattern=[[fp4.DOWN_WORDS, b - a], [1, fp4.DOWN_WORDS]],
                                          offset=(me * G + a - e * G) * fp4.DOWN_WORDS,
                                          scalar_offset=ids[0:1, e : e + 1], indirect_dim=0), **fp4.LOAD)
                a = b
                if a == t * P + filled(t):
                    open_down(t)
            down_loaded += 1

    def project(e):
        load_gate_up(e + _RING)
        load_down(e + 1)

        def tile(a):
            i = e * fp4.INPUT_TILES + a
            open_gate_up(i + _WIDE)
            return rings.gate_up[i % _WIDE]

        banks = fp4.gate_up_sums(xq, tile)
        return fp4.unscaled(banks, x_scale)

    def finish(e, gate, up):
        nonlocal turned
        fp4.gated(gate, up, weights[0:T, e : e + 1], limit)
        if quantize is not None:
            quantize(up)
        mine, peer = (_sb((T, G // 2, 8), nl.bfloat16) for _ in range(2))
        nisa.tensor_copy(dst=mine.reshape((T, fp4.HALF)), src=up)
        nisa.sendrecv(src=mine, dst=peer, send_to_rank=1 - me, recv_from_rank=1 - me)
        for half, owner in ((mine, me), (peer, 1 - me)):
            start = e * G + owner * (G // 2)
            nisa.tensor_copy(dst=products[0:T, start : start + G // 2, 0:8], src=half)
        while turned < tiles and turned * P + filled(turned) <= (e + 1) * G:
            t, m = turned, filled(turned)
            h = _sb((P, 8, T), nl.bfloat16)
            for r in range(8):
                bank = nl.ndarray((P, T), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=bank[0:m, 0:T], data=products.select(dim=2, index=r)[0:T, t * P : t * P + m])
                nisa.tensor_copy(dst=h[0:m, r, 0:T], src=bank[0:m, 0:T])
            ready.append((t, m, h))
            turned += 1

    def add_down():
        while ready:
            t, m, h = ready.pop(0)
            weights_of = rings.down[t % _RING][0:m]
            for c, total in enumerate(totals):
                columns = (c * _DOWN_CHUNK, (c + 1) * _DOWN_CHUNK)
                for r in range(8):
                    nisa.nc_matmul(dst=total, stationary=h[0:m, r, 0:T], moving=fp4.row(weights_of, r, *columns),
                                   accumulate=t + r > 0)

    ready = []
    current = None
    for e in range(n):
        on_expert()
        following = project(e)
        if current is not None:
            finish(e - 1, *current)
            add_down()
        current = following
    finish(n - 1, *current)
    add_down()

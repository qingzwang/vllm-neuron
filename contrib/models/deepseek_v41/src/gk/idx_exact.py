# SPDX-License-Identifier: Apache-2.0
"""Exact fp32 top-k of the decode indexer's candidates, ties by the lowest key position. nisa.topk ranks bf16 values only.

The lanes' candidates arrive with their fp32 scores and positions: row t on partitions 16 t .. 16 t + 15, F columns each.

  1. t = the k-th largest value of each row, by a 32-step radix search on a uint32 key with the order of the fp32 values
     (bits ^ 0x80000000 for a non-negative value, ~bits for a negative one); each step is a compare and a count.
  2. If more than k values are >= t, a 21-step radix search over the positions of the values equal to t finds the last one
     to take.
  3. Selected: value > t, or value == t and position <= that one.

Returned as bf16 ranking values for the merge's top-k: 1.0 selected, 0.5 selected without a key (fewer than k candidates),
-1.0 not selected. Counts are sums on the PE in fp32, below 2^24 and so exact."""

import nki.isa as nisa
import nki.language as nl

P_MAX = 128
SNAKE = 16
POS_BITS = 21  # positions < 2^21 (ratio-1 keys at a 1M capacity: < 2^20)


def _sb(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _sbz(shape, dtype=nl.float32):
    t = _sb(shape, dtype)
    nisa.memset(dst=t, value=0)
    return t


def consts():
    """Per-trace constants: ones_blk fp32 [128, 128] (1 where both partitions are in the same 16-row block),
    bitc uint32 [128, 32] (column b = 1 << b), c80 / cff uint32 [128, 1] (0x80000000 / 0xFFFFFFFF), part16 fp32
    [128, 1] (partition % 16)."""
    pi = _sb((P_MAX, 1), nl.int32)
    nisa.iota(dst=pi, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    pb = _sb((P_MAX, 1), nl.int32)
    nisa.tensor_scalar(dst=pb, data=pi, op0=nl.right_shift, operand0=4)
    pbf = _sb((P_MAX, 1))
    nisa.tensor_copy(dst=pbf, src=pb)
    ji = _sb((P_MAX, P_MAX), nl.int32)
    nisa.iota(dst=ji, pattern=[[1, P_MAX]], offset=0, channel_multiplier=0)
    nisa.tensor_scalar(dst=ji, data=ji, op0=nl.right_shift, operand0=4)
    jf = _sb((P_MAX, P_MAX))
    nisa.tensor_copy(dst=jf, src=ji)
    ones_blk = _sb((P_MAX, P_MAX))
    nisa.tensor_scalar(dst=ones_blk, data=jf, op0=nl.equal, operand0=pbf)
    one = _sb((P_MAX, 32), nl.uint32)
    nisa.memset(dst=one, value=1)
    sh = _sb((P_MAX, 32), nl.uint32)
    nisa.iota(dst=sh, pattern=[[1, 32]], offset=0, channel_multiplier=0)
    bitc = _sb((P_MAX, 32), nl.uint32)
    nisa.tensor_tensor(dst=bitc, data1=one, data2=sh, op=nl.left_shift)
    c80 = _sb((P_MAX, 1), nl.uint32)
    nisa.tensor_copy(dst=c80, src=bitc[0:P_MAX, 31:32])
    cff = _sb((P_MAX, 1), nl.int32)
    nisa.memset(dst=cff, value=-1)
    p16 = _sb((P_MAX, 1), nl.int32)
    nisa.tensor_scalar(dst=p16, data=pi, op0=nl.bitwise_and, operand0=SNAKE - 1)
    part16 = _sb((P_MAX, 1))
    nisa.tensor_copy(dst=part16, src=p16)
    return dict(ones_blk=ones_blk, bitc=bitc, c80=c80, cff=cff.view(nl.uint32), part16=part16)


def row_sum(dst_sb, src_sb, c, ncols=1):
    """dst [128, n] fp32 SBUF = per-row (16-partition block) sums of src [128, n] fp32, on every partition of the row."""
    ps = nl.ndarray((P_MAX, ncols), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=ps, stationary=c["ones_blk"], moving=src_sb, is_stationary_onezero=True, accumulate=False)
    nisa.tensor_copy(dst=dst_sb, src=ps)


def key_to_f32(dst_u, key_u, c, w):
    """dst = FP32 bits of the order-preserving uint32 key (inverse map) on [128, 1] tiles; w = scratch dict."""
    nisa.tensor_tensor(dst=w["a"], data1=key_u, data2=c["c80"], op=nl.bitwise_xor)  # non-negative: key ^ 2^31
    nisa.tensor_tensor(dst=dst_u, data1=key_u, data2=c["cff"], op=nl.bitwise_xor)  # negative: ~key
    nisa.tensor_scalar(dst=w["t"], data=key_u, op0=nl.right_shift, operand0=31)
    nisa.tensor_copy(dst=w["p"], src=w["t"])
    nisa.tensor_copy_predicated(dst=dst_u, src=w["a"], predicate=w["p"])


def exact_topk(v, pos, k: int, c, dbg=None):
    """v [128, F] fp32 SBUF (modified: -0 -> +0), pos [128, F] fp32 SBUF (exact ints, -1 dead) -> selv [128, F] bf16
    SBUF (1.0 / 0.5 / -1.0, see the module doc)."""
    F = v.shape[1]
    nisa.tensor_scalar(dst=v, data=v, op0=nl.add, operand0=0.0)
    w = dict(a=_sb((P_MAX, 1), nl.uint32), t=_sb((P_MAX, 1), nl.uint32), p=_sb((P_MAX, 1), nl.uint8))
    T = _sbz((P_MAX, 1), nl.uint32)
    cand = _sb((P_MAX, 1), nl.uint32)
    fb = _sb((P_MAX, 1), nl.uint32)
    junk = _sb((P_MAX, F))
    cnt = _sb((P_MAX, 1))
    tot = _sb((P_MAX, 1))
    cond = _sb((P_MAX, 1))
    cu = _sb((P_MAX, 1), nl.uint32)
    for b in range(31, -1, -1):
        nisa.tensor_tensor(dst=cand, data1=T, data2=c["bitc"][0:P_MAX, b:b + 1], op=nl.bitwise_or)
        key_to_f32(fb, cand, c, w)
        nisa.tensor_scalar_reduce(dst=junk, data=v, op0=nl.greater_equal, operand0=fb.view(nl.float32),
                                  reduce_op=nl.add, reduce_res=cnt)
        row_sum(tot, cnt, c)
        nisa.tensor_scalar(dst=cond, data=tot, op0=nl.greater_equal, operand0=float(k))
        nisa.tensor_copy(dst=cu, src=cond)
        if b:
            nisa.tensor_scalar(dst=cu, data=cu, op0=nl.left_shift, operand0=b)
        nisa.tensor_tensor(dst=T, data1=T, data2=cu, op=nl.bitwise_or)
    tb = _sb((P_MAX, 1), nl.uint32)
    key_to_f32(tb, T, c, w)
    t = tb.view(nl.float32)
    # counts > t / >= t, and the tie mask
    gt = _sb((P_MAX, F))
    nisa.tensor_scalar(dst=gt, data=v, op0=nl.greater, operand0=t)
    eq = _sb((P_MAX, F))
    nisa.tensor_scalar(dst=eq, data=v, op0=nl.equal, operand0=t)
    c_gt, c_eq = _sb((P_MAX, 1)), _sb((P_MAX, 1))
    nisa.tensor_reduce(dst=c_gt, op=nl.add, data=gt, axis=1)
    nisa.tensor_reduce(dst=c_eq, op=nl.add, data=eq, axis=1)
    n_gt, n_eq = _sb((P_MAX, 1)), _sb((P_MAX, 1))
    row_sum(n_gt, c_gt, c)
    row_sum(n_eq, c_eq, c)
    # need = k - n_gt ties a row; branch iff some row has n_gt + n_eq > k
    need = _sb((P_MAX, 1))
    nisa.tensor_scalar(dst=need, data=n_gt, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=float(k))
    over = _sb((P_MAX, 1))
    nisa.tensor_tensor(dst=over, data1=n_eq, data2=need, op=nl.greater)
    # a row with fewer than k live candidates has its cut at the dead value (-1e30) and "ties" there by the thousand
    # (short contexts, idle slots): every one of them is selected (as 0.5) with or without the position search, so
    # such a row must not trigger the branch (it cost ~1.5 ms a step whenever a slot was short or idle)
    tlive = _sb((P_MAX, 1))
    nisa.tensor_scalar(dst=tlive, data=t, op0=nl.greater, operand0=-1.0e29)
    nisa.tensor_tensor(dst=over, data1=over, data2=tlive, op=nl.multiply)
    anyo = _sb((1, 1))
    nisa.tensor_partition_reduce(dst=anyo, op=nl.maximum, data=over)
    fi = _sb((1, 1), nl.int32)
    nisa.tensor_copy(dst=fi, src=anyo)
    flag = nisa.scalar_load(fi)
    # P*: default 2^23 - 1 (every tie selected: tie positions are < 2^21, non-ties sit at 2^23); the branch finds the
    # need-th smallest tie position
    pstar = _sb((P_MAX, 1))
    nisa.memset(dst=pstar, value=float((1 << 23) - 1))
    pt = _sb((P_MAX, F))  # tie positions, 2^23 elsewhere
    nisa.tensor_scalar(dst=pt, data=pos, op0=nl.subtract, operand0=float(1 << 23))
    nisa.tensor_tensor(dst=pt, data1=pt, data2=eq, op=nl.multiply)
    nisa.tensor_scalar(dst=pt, data=pt, op0=nl.add, operand0=float(1 << 23))
    Pu = _sbz((P_MAX, 1), nl.uint32)
    pc_u = _sbz((P_MAX, 1), nl.uint32)
    pc_f = _sbz((P_MAX, 1))
    pj = _sbz((P_MAX, F))
    pcnt = _sbz((P_MAX, 1))
    ptot = _sbz((P_MAX, 1))
    pcond = _sbz((P_MAX, 1))
    pcu = _sbz((P_MAX, 1), nl.uint32)

    def ties(_):
        for b in range(POS_BITS - 1, -1, -1):
            # cand = P | 2^b: keep it if fewer than `need` ties lie below it
            nisa.tensor_tensor(dst=pc_u, data1=Pu, data2=c["bitc"][0:P_MAX, b:b + 1], op=nl.bitwise_or)
            nisa.tensor_copy(dst=pc_f, src=pc_u)
            nisa.tensor_scalar_reduce(dst=pj, data=pt, op0=nl.less, operand0=pc_f, reduce_op=nl.add, reduce_res=pcnt)
            row_sum(ptot, pcnt, c)
            nisa.tensor_tensor(dst=pcond, data1=ptot, data2=need, op=nl.less)
            nisa.tensor_copy(dst=pcu, src=pcond)
            if b:
                nisa.tensor_scalar(dst=pcu, data=pcu, op0=nl.left_shift, operand0=b)
            nisa.tensor_tensor(dst=Pu, data1=Pu, data2=pcu, op=nl.bitwise_or)
        nisa.tensor_copy(dst=pstar, src=Pu, engine=nisa.engine.vector)

    nl.fori_loop(0, flag, ties)
    # sel = gt + eq * (pos <= P*)
    sel = _sb((P_MAX, F))
    nisa.tensor_scalar(dst=sel, data=pt, op0=nl.less_equal, operand0=pstar)
    nisa.tensor_tensor(dst=sel, data1=sel, data2=gt, op=nl.add)
    live = _sb((P_MAX, F))
    nisa.tensor_scalar(dst=live, data=pos, op0=nl.greater_equal, operand0=0.0, op1=nl.multiply, operand1=0.5)
    nisa.tensor_scalar(dst=live, data=live, op0=nl.add, operand0=1.5)
    nisa.tensor_tensor(dst=live, data1=live, data2=sel, op=nl.multiply)
    selv = _sb((P_MAX, F), nl.bfloat16)
    nisa.tensor_scalar(dst=selv, data=live, op0=nl.subtract, operand0=1.0)
    if dbg is not None:
        dbg.update(t=t, n_gt=n_gt, n_eq=n_eq, pstar=pstar, flag=fi)
    return selv



# SPDX-License-Identifier: Apache-2.0
"""One fused NKI kernel for a Qwen3.8 GatedDeltaNet decode step on one TP rank.

The kernel replaces every decode op of a GDN layer from the input projection to
the gated RMSNorm, so a GDN decode layer is this kernel plus ``o_proj`` and the
all-reduce. It reads and writes the paged recurrent state in place.

Per rank (TP 4): 4 key heads and 12 value heads of 128. With LNC 2 the two
physical cores split the heads: core ``c`` owns key heads ``2c, 2c + 1``, value
heads ``6c .. 6c + 5`` and their conv channels, so the cores never write the
same bytes. The rank layouts (see ``Qwen38GatedDeltaNet``) keep each core's data
contiguous, so every large DMA moves >= 3 KiB per partition:

* ``w_in [2, H, W]``: per core q (256) | k (256) | v (768) | z (768) | b (6) | a (6) | pad.
* ``conv_w [2, 1280, 4]`` and the conv state ``[2560, 3]`` in core-blocked channel order.
* the ssm state ``[K, 12, V]`` fp32 (K major), so partition ``i`` of a row's 6 heads is one run.

Steps on one core, for ``B <= 128`` rows (row ``b`` on partition ``b``):

1. ``x [B, H]`` -> ``x^T`` by PE transposes; the input projection with ``x^T`` as
   the stationary operand gives ``[B, features]``.
2. Causal conv (4 taps) + SiLU in ``[B, C]`` layout against the conv state of the
   row's read page; the shifted conv window goes to the row's write page.
3. l2norm of q and k, ``beta = sigmoid(b)``, ``e = exp(-exp(A_log) * softplus(a + dt_bias))``,
   ``c = q^.k^``, all per partition.
4. Rows in blocks of 32: one DMA per row brings ``S [K, 6, V]`` (fp32). Per head
   one fp32 matmul with ``S_h`` as the stationary and ``[k^, q^]`` as the 2 moving
   columns gives ``k^T S`` and ``q^T S``; matmuls with an identity put them in
   ``[B, V]`` layout on the block's partitions. There ``D = beta * (v - e * k^T S)``
   and ``o = e * q^T S + c * D``. The rank-1 update ``k^ (x) D`` of one state is one
   matmul over the 32-row block: the stationary is ``k^`` masked to the state's
   row, the moving is ``D`` of the block. One fused Vector op per state does
   ``S <- S * e + k^ (x) D``, and one DMA per row writes the row's state back.
5. Gated RMSNorm ``w * rmsnorm(o) * silu(z)`` -> ``out [B, 768]`` for the core's heads.

A padded row may read a garbage page (NaN): row masks are selects (not
multiplies), ``D`` of a padded row is zeroed before the block matmul, and every
transpose keeps rows apart, so a NaN never reaches another row. A padded row
writes to its write page, which the caller sets to the null page 0.
"""

from __future__ import annotations

import math

import nki
import nki.isa as nisa
import nki.language as nl

P = 128
K_DIM = 128  # key head dim
V_DIM = 128  # value head dim
KEY_HEADS = 2  # per physical core
VALUE_HEADS = 6  # per physical core
QK = KEY_HEADS * K_DIM  # 256
VW = VALUE_HEADS * V_DIM  # 768
CC = 2 * QK + VW  # 1280 conv channels per core
CORE_W = 2064  # q | k | v | z | b | a | pad, per core
O_Z = CC  # 1280
O_B = O_Z + VW  # 2048
O_A = O_B + VALUE_HEADS  # 2054
TAPS = 4
ROW_BLOCK = 32  # partition tile of the rank-1 update matmul
STATE_ROWS = 32  # rows of state resident per sub-block; must equal ROW_BLOCK
KC_GROUP = 4  # 128-row weight chunks per DMA
PSUM_F32 = 512  # fp32 elements of one 2 KB PSUM bank
# k^T S and q^T S with a bf16 copy of S (cast on the Scalar engine) as the
# stationary: one bf16 pass instead of the two-pass fp32 matmul (3x less PE
# time). The state stays fp32 in HBM; see OPTIMIZATION_LOG for the error study.
KVQ_BF16 = True

HWDGE = nisa.dge_mode.hwdge
# The state write-backs go on the GpSimd queue (on the Scalar queue each write
# waited for its row update and stalled the bf16 casts behind it), the reads on the
# Sync queue, so the two streams are issued in parallel.
WRITE_QUEUE = nisa.engine.sync


def kernel_assert(condition: bool, text: str) -> None:
    assert condition, f"[NCC_INKI016] Kernel validation exception: {text}"


def gdn_decode_kernel(
    x,
    w_in,
    conv_w,
    a_log,
    dt_bias,
    norm_w,
    read_pages,
    write_pages,
    valid,
    state,
    conv_offset: int,
    ssm_offset: int,
    page_elems: int,
    eps: float,
    ssm_dtype: str = "float32",
):
    """Fused GDN decode step. Returns ``(out [B, 1536] bf16, state)``.

    Args:
        x: [B, H] bf16 hidden states (after the input norm).
        w_in: [2, H, W >= CORE_W] bf16 input projection, one block per core.
        conv_w: [2 * 1280, 4] bf16 conv taps (oldest first), core-blocked channels.
        a_log, dt_bias: [12] fp32.
        norm_w: [128] bf16 gated RMSNorm weight.
        read_pages, write_pages: [B, 1] int32 recurrent state pages. A padded row must
            read a page with a finite state (the caller gives it the page of row 0) and
            write the null page: the k^T S matmul of a 32-row tile sums every row's state
            with zero weights, so a NaN in a padded row's state would reach the real rows.
        valid: [B, 1] fp32, 1.0 for a real row.
        state: the bf16 state-cache carrier itself (any shape, contiguous). Pass the
            carrier, not a view: an aliased view of a graph input makes the compiler
            copy the whole carrier for each layer.
        page_elems: the page stride of the carrier, in bf16 elements.
        conv_offset: offset of the conv state [2560, 3] bf16 in a page, in bf16 elements.
        ssm_offset: offset of the ssm state [K 128, Hv 12, V 128] fp32 in a page, in bf16 elements.
        eps: RMSNorm epsilon.
        ssm_dtype: the HBM dtype of the ssm state: "float32", or "float16" / "bfloat16"
            (16-bit storage; ``ssm_offset`` is then in 16-bit elements too). The math
            stays fp32 in SBUF either way.
    """
    B, H = x.shape
    kernel_assert(B <= P, f"at most {P} rows, got {B}")
    kernel_assert(H % (P * KC_GROUP) == 0, f"hidden size must be a multiple of {P * KC_GROUP}")
    kernel_assert(tuple(w_in.shape[:2]) == (2, H) and w_in.shape[2] >= CORE_W,
                  f"w_in must be [2, H, >= {CORE_W}]")
    kernel_assert(ssm_dtype in ("float32", "float16", "bfloat16"), f"ssm dtype {ssm_dtype}")
    kernel_assert(ssm_dtype != "float32" or ssm_offset % 2 == 0, "the fp32 state must be 4-byte aligned")
    kernel_assert(page_elems % 2 == 0, "the page stride must be 4-byte aligned")
    total = math.prod(state.shape)
    kernel_assert(total % page_elems == 0, "the carrier must hold whole pages")
    pages = state.reshape((total // page_elems, page_elems))

    n_prg = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    kernel_assert(n_prg in (1, 2), "the grid must be 1 or 2")
    out = nl.ndarray((B, 2 * VW), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    cores = [nl.program_id(0)] if n_prg == 2 else [0, 1]
    for c in cores:
        _core_step(c, x, w_in, conv_w, a_log, dt_bias, norm_w, read_pages, write_pages,
                   valid, pages, out, B, H, conv_offset, ssm_offset, page_elems, eps, ssm_dtype)
    return out, state


def _core_step(c, x, w_in, conv_w, a_log, dt_bias, norm_w, read_pages, write_pages,
               valid, state, out, B, H, conv_offset, ssm_offset, page_elems, eps, ssm_dtype="float32"):
    f32, bf16 = nl.float32, nl.bfloat16
    n_kc = H // P

    # ---------------- row metadata ----------------
    rd_col = _rows(B, (1,), nl.int32)
    wr_col = _rows(B, (1,), nl.int32)
    nisa.dma_copy(dst=rd_col, src=read_pages[0:B, 0:1])
    nisa.dma_copy(dst=wr_col, src=write_pages[0:B, 0:1])
    rd_row = nl.ndarray((1, B), dtype=nl.int32, buffer=nl.sbuf)
    wr_row = nl.ndarray((1, B), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=rd_row, src=read_pages.reshape((1, B))[0:1, 0:B])
    nisa.dma_copy(dst=wr_row, src=write_pages.reshape((1, B))[0:1, 0:B])
    valid_f = _rows(B, (1,), f32)
    nisa.dma_copy(dst=valid_f, src=valid[0:B, 0:1])
    valid_u8 = _rows(B, (1,), nl.uint8)
    nisa.tensor_copy(dst=valid_u8, src=valid_f)

    # ---------------- 1. x^T and the input projection ----------------
    x_sb = _rows(B, (H,), bf16)
    nisa.dma_copy(dst=x_sb, src=x[0:B, 0:H])
    xT = nl.ndarray((P, n_kc, B), dtype=bf16, buffer=nl.sbuf)
    for kc in range(n_kc):
        t_ps = nl.ndarray((P, B), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=t_ps, data=x_sb[0:B, kc * P:(kc + 1) * P])
        nisa.tensor_copy(dst=xT[0:P, kc, 0:B], src=t_ps)

    # PSUM groups of <= 512 columns over the core block [0, O_A + 6)
    groups = [(0, 512), (512, 1024), (1024, 1536), (1536, 2048), (2048, O_A + VALUE_HEADS)]
    ps = [_rows(B, (g1 - g0,), f32, nl.psum) for g0, g1 in groups]
    row_stride = w_in.shape[2]
    for kg in range(n_kc // KC_GROUP):
        w_sb = nl.ndarray((P, KC_GROUP, CORE_W), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=w_sb,
            src=w_in.ap(
                pattern=[[row_stride, P], [P * row_stride, KC_GROUP], [1, CORE_W]],
                offset=(c * H + kg * KC_GROUP * P) * row_stride,
            ),
            dge_mode=HWDGE,
        )
        for g in range(KC_GROUP):
            kc = kg * KC_GROUP + g
            for (g0, g1), p_t in zip(groups, ps):
                nisa.nc_matmul(dst=p_t, stationary=xT[0:P, kc, 0:B], moving=w_sb[0:P, g, g0:g1],
                               accumulate=kc > 0)

    # The reference rounds the projection to bf16.
    proj = _rows(B, (O_A + VALUE_HEADS,), bf16)
    for (g0, g1), p_t in zip(groups, ps):
        nisa.tensor_copy(dst=proj[0:B, g0:g1], src=p_t)
    mixed = proj[0:B, 0:CC]
    z_sb = proj[0:B, O_Z:O_Z + VW]
    ba = _rows(B, (2 * VALUE_HEADS,), f32)
    nisa.tensor_copy(dst=ba, src=proj[0:B, O_B:O_A + VALUE_HEADS])

    # ---------------- 2. causal conv + SiLU ----------------
    n_cs = CC * (TAPS - 1)
    cs = _rows(B, (CC, TAPS - 1), bf16)
    nisa.dma_copy(
        dst=cs,
        src=state.ap(pattern=[[page_elems, B], [1, n_cs]], offset=conv_offset + c * n_cs,
                     vector_offset=rd_col, indirect_dim=0),
    )
    cw = _rows(B, (CC, TAPS), bf16)
    nisa.dma_copy(dst=cw, src=conv_w.ap(pattern=[[0, B], [1, CC * TAPS]], offset=c * CC * TAPS),
                  dge_mode=HWDGE)
    prod = _rows(B, (CC, TAPS - 1), f32)
    nisa.tensor_tensor(dst=prod, data1=cs, data2=cw[0:B, 0:CC, 0:TAPS - 1], op=nl.multiply)
    hist = _rows(B, (CC,), f32)
    nisa.tensor_reduce(dst=hist, op=nl.add, data=prod, axis=(2,))
    pre = _rows(B, (CC,), f32)
    nisa.tensor_tensor(dst=pre, data1=mixed, data2=cw[0:B, 0:CC, TAPS - 1], op=nl.multiply)
    nisa.tensor_tensor(dst=pre, data1=pre, data2=hist, op=nl.add)
    act_raw = _rows(B, (CC,), bf16)
    nisa.activation(dst=act_raw, op=nl.silu, data=pre)
    act = _rows(B, (CC,), bf16)
    nisa.select_reduce(dst=act, predicate=valid_u8.broadcast(1, CC), on_true=act_raw, on_false=0.0)

    ncs = _rows(B, (CC, TAPS - 1), bf16)
    nisa.tensor_copy(dst=ncs[0:B, 0:CC, 0:TAPS - 2], src=cs[0:B, 0:CC, 1:TAPS - 1])
    nisa.tensor_copy(dst=ncs[0:B, 0:CC, TAPS - 2], src=mixed)
    nisa.dma_copy(
        dst=state.ap(pattern=[[page_elems, B], [1, n_cs]], offset=conv_offset + c * n_cs,
                     vector_offset=wr_col, indirect_dim=0),
        src=ncs,
    )

    # ---------------- 3. l2norm, gates ----------------
    sq = _rows(B, (2 * QK,), f32)
    nisa.tensor_tensor(dst=sq, data1=act[0:B, 0:2 * QK], data2=act[0:B, 0:2 * QK], op=nl.multiply)
    ssq = _rows(B, (2 * KEY_HEADS,), f32)
    nisa.tensor_reduce(dst=ssq, op=nl.add, data=sq.reshape((B, 2 * KEY_HEADS, K_DIM)), axis=(2,))
    rs = _rows(B, (2 * KEY_HEADS,), f32)
    nisa.activation(dst=rs, op=nl.rsqrt, data=ssq, bias=_const_col(B, 1e-6))
    nisa.tensor_scalar(dst=rs[0:B, 0:KEY_HEADS], data=rs[0:B, 0:KEY_HEADS],
                       op0=nl.multiply, operand0=1.0 / math.sqrt(K_DIM))
    # q^ | k^ : [B, 4, 128] fp32
    qkh = _rows(B, (2 * KEY_HEADS, K_DIM), f32)
    nisa.tensor_tensor(dst=qkh, data1=act[0:B, 0:2 * QK].reshape((B, 2 * KEY_HEADS, K_DIM)),
                       data2=rs.expand_dim(2).broadcast(2, K_DIM), op=nl.multiply)
    qk_prod = _rows(B, (KEY_HEADS, K_DIM), f32)
    nisa.tensor_tensor(dst=qk_prod, data1=qkh[0:B, 0:KEY_HEADS, 0:K_DIM],
                       data2=qkh[0:B, KEY_HEADS:2 * KEY_HEADS, 0:K_DIM], op=nl.multiply)
    cdot = _rows(B, (KEY_HEADS,), f32)
    nisa.tensor_reduce(dst=cdot, op=nl.add, data=qk_prod, axis=(2,))
    kh_bf = _rows(B, (KEY_HEADS, K_DIM), bf16)
    nisa.tensor_copy(dst=kh_bf, src=qkh[0:B, KEY_HEADS:2 * KEY_HEADS, 0:K_DIM])

    # [K, B, 2] moving columns (k^, q^) per key head, fp32
    kq = []
    for j in range(KEY_HEADS):
        kq_j = nl.ndarray((K_DIM, B, 2), dtype=f32, buffer=nl.sbuf)
        for col, head in ((0, KEY_HEADS + j), (1, j)):
            t_ps = nl.ndarray((K_DIM, B), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=t_ps, data=qkh[0:B, head, 0:K_DIM])
            nisa.tensor_copy(dst=kq_j[0:K_DIM, 0:B, col], src=t_ps)
        if KVQ_BF16:
            kq_jb = nl.ndarray((K_DIM, B, 2), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=kq_jb, src=kq_j)
            kq_j = kq_jb
        kq.append(kq_j)

    # gates [B, 6]
    hv0 = c * VALUE_HEADS
    alog_b = _rows(B, (VALUE_HEADS,), f32)
    dt_b = _rows(B, (VALUE_HEADS,), f32)
    nisa.dma_copy(dst=alog_b, src=a_log.ap(pattern=[[0, B], [1, VALUE_HEADS]], offset=hv0))
    nisa.dma_copy(dst=dt_b, src=dt_bias.ap(pattern=[[0, B], [1, VALUE_HEADS]], offset=hv0))
    beta = _rows(B, (VALUE_HEADS,), f32)
    nisa.activation(dst=beta, op=nl.sigmoid, data=ba[0:B, 0:VALUE_HEADS])
    sp = _rows(B, (VALUE_HEADS,), f32)
    nisa.tensor_tensor(dst=sp, data1=ba[0:B, VALUE_HEADS:2 * VALUE_HEADS], data2=dt_b, op=nl.add)
    nisa.activation(dst=sp, op=nl.softplus, data=sp)
    expa = _rows(B, (VALUE_HEADS,), f32)
    nisa.activation(dst=expa, op=nl.exp, data=alog_b)
    g = _rows(B, (VALUE_HEADS,), f32)
    nisa.scalar_tensor_tensor(dst=g, data=sp, op0=nl.multiply, operand0=-1.0, op1=nl.multiply, operand1=expa)
    e_raw = _rows(B, (VALUE_HEADS,), f32)
    nisa.activation(dst=e_raw, op=nl.exp, data=g)
    e = _rows(B, (VALUE_HEADS,), f32)
    nisa.select_reduce(dst=e, predicate=valid_u8.broadcast(1, VALUE_HEADS), on_true=e_raw, on_false=1.0)
    nbe = _rows(B, (VALUE_HEADS,), f32)  # -beta * e
    nisa.scalar_tensor_tensor(dst=nbe, data=beta, op0=nl.multiply, operand0=-1.0, op1=nl.multiply, operand1=e)
    # beta * v  [B, 6, V]
    bv = _rows(B, (VALUE_HEADS, V_DIM), f32)
    nisa.tensor_tensor(dst=bv, data1=act[0:B, 2 * QK:CC].reshape((B, VALUE_HEADS, V_DIM)),
                       data2=beta.expand_dim(2).broadcast(2, V_DIM), op=nl.multiply)

    ident = _identity(P)
    # e of each (head, row) broadcast over the K partitions: eb[i, h, b] = e[b, h]
    e_rep = _rows(B, (VALUE_HEADS, K_DIM), f32)
    nisa.tensor_copy(dst=e_rep, src=e.expand_dim(2).broadcast(2, K_DIM))
    eb = nl.ndarray((K_DIM, VALUE_HEADS, B), dtype=f32, buffer=nl.sbuf)
    for h in range(VALUE_HEADS):
        eb_ps = nl.ndarray((K_DIM, B), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=eb_ps, stationary=e_rep[0:B, h, 0:K_DIM], moving=ident[0:B, 0:B])
        nisa.tensor_copy(dst=eb[0:K_DIM, h, 0:B], src=eb_ps)

    # k^ masked to one row per state: km[p, s, :] = k^[p] where p % 32 == s, else 0
    sel = _row_block_mask(B)
    km = []
    for j in range(KEY_HEADS):
        km_j = _rows(B, (ROW_BLOCK, K_DIM), bf16)
        nisa.select_reduce(dst=km_j, predicate=sel.expand_dim(2).broadcast(2, K_DIM),
                           on_true=kh_bf[0:B, j:j + 1, 0:K_DIM].broadcast(1, ROW_BLOCK), on_false=0.0)
        km.append(km_j)

    o_d = _rows(B, (VALUE_HEADS, V_DIM), f32)  # (q^ . k^) D, rows on their own partitions
    o_qx = _rows(P, (VALUE_HEADS, V_DIM), f32)  # e q^T S, row b on partition b ^ 32
    d_bf = _rows(B, (VALUE_HEADS, V_DIM), bf16)
    s16 = ssm_dtype != "float32"
    s_dt = {"float32": f32, "float16": nl.float16, "bfloat16": bf16}[ssm_dtype]
    if s16:
        st32 = state.view(s_dt)  # [pages, page_elems] 16-bit
        s_off = ssm_offset + c * VALUE_HEADS * V_DIM  # 16-bit elements in a page
    else:
        st32 = state.view(f32)  # [pages, page_elems / 2]
        s_off = ssm_offset // 2 + c * VALUE_HEADS * V_DIM  # fp32 elements in a page
    s_pattern = [[2 * VALUE_HEADS * V_DIM, K_DIM], [1, VALUE_HEADS * V_DIM]]

    # ---------------- 4. recurrence ----------------
    # Row tiles of 32 rows. For each row and key head ONE matmul gives k^T S and q^T S of
    # its 3 value heads: the moving is the bf16 S [K, 3 * V], the stationary is [K, 64]:
    # k^ in column `slot` and q^ in column `32 + slot` of a 64-column PE tile (or q^ first
    # when the tile base is an odd multiple of 32). Accumulating the 32 rows of a tile in
    # one PSUM tile leaves k^T S of row b on partition b (where D needs it) and q^T S on
    # partition b ^ 32: e q^T S is computed there with a flipped copy of e, and one DMA
    # flips it back at the end. No transposes.
    hpk = VALUE_HEADS // KEY_HEADS
    m_lo, m_hi = _slot_masks()
    e_x = _rows(P, (VALUE_HEADS,), f32)  # e of row b on partition b ^ 32
    for t0 in range(0, B, ROW_BLOCK):
        n = min(ROW_BLOCK, B - t0)
        nisa.dma_copy(dst=e_x[t0 ^ ROW_BLOCK:(t0 ^ ROW_BLOCK) + n, 0:VALUE_HEADS], src=e[t0:t0 + n, 0:VALUE_HEADS])
    for r0 in range(0, B, STATE_ROWS):
        rows = min(STATE_ROWS, B - r0)
        base, xb = r0, r0 ^ ROW_BLOCK
        pe0 = r0 - r0 % (2 * ROW_BLOCK)  # 64-column PE tile of this row tile
        k_first = r0 % (2 * ROW_BLOCK) == 0
        # stationary of each (slot, key head): [K, slot, 64] bf16
        kqm = []
        for j in range(KEY_HEADS):
            lo, hi = (0, 1) if k_first else (1, 0)  # kq columns: 0 = k^, 1 = q^
            t_lo = nl.ndarray((K_DIM, ROW_BLOCK, 2 * ROW_BLOCK), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=t_lo[0:K_DIM, 0:rows, :], data1=m_lo[0:K_DIM, 0:rows, :],
                               data2=kq[j][0:K_DIM, r0:r0 + rows, lo:lo + 1].broadcast(2, 2 * ROW_BLOCK),
                               op=nl.multiply)
            t_hi = nl.ndarray((K_DIM, ROW_BLOCK, 2 * ROW_BLOCK), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=t_hi[0:K_DIM, 0:rows, :], data1=m_hi[0:K_DIM, 0:rows, :],
                               data2=kq[j][0:K_DIM, r0:r0 + rows, hi:hi + 1].broadcast(2, 2 * ROW_BLOCK),
                               op=nl.multiply)
            nisa.tensor_tensor(dst=t_lo[0:K_DIM, 0:rows, :], data1=t_lo[0:K_DIM, 0:rows, :],
                               data2=t_hi[0:K_DIM, 0:rows, :], op=nl.add)
            kqm.append(t_lo)
        S = []
        # Page ids go through a register (scalar_load, ordered after the id DMA by the
        # compiler). An SBUF scalar_offset read by the DMA queue can race the id DMA and
        # gather with stale SBUF data: out-of-bounds in the full model at B > 32.
        for b in range(r0, r0 + rows):
            s_b = nl.ndarray((K_DIM, VALUE_HEADS, V_DIM), dtype=f32, buffer=nl.sbuf)
            s_ld = nl.ndarray((K_DIM, VALUE_HEADS, V_DIM), dtype=s_dt, buffer=nl.sbuf) if s16 else s_b
            nisa.dma_copy(dst=s_ld, src=st32.ap(pattern=s_pattern, offset=s_off,
                                               scalar_offset=nisa.scalar_load(rd_row[0:1, b:b + 1]), indirect_dim=0),
                          dge_mode=HWDGE)
            if s16:
                nisa.tensor_copy(dst=s_b, src=s_ld)
            S.append(s_b)
        S_mm = []
        for i in range(rows):
            s_bf = nl.ndarray((K_DIM, VALUE_HEADS, V_DIM), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=s_bf, op=nl.copy, data=S[i])
            S_mm.append(s_bf)
        kvq = []
        for j in range(KEY_HEADS):
            ps = nl.ndarray((P, PSUM_F32), dtype=f32, buffer=nl.psum)  # one full bank
            for i in range(rows):
                nisa.nc_matmul(dst=ps[pe0:pe0 + 2 * ROW_BLOCK, 0:hpk * V_DIM],
                               stationary=kqm[j][0:K_DIM, i, 0:2 * ROW_BLOCK],
                               moving=S_mm[i].reshape((K_DIM, VALUE_HEADS * V_DIM))[0:K_DIM, j * hpk * V_DIM:(j + 1) * hpk * V_DIM],
                               tile_position=(0, pe0), tile_size=(P, 2 * ROW_BLOCK),
                               accumulate=(i > 0))
            kvq.append(ps)
        rr = slice(base, base + rows)
        xr = slice(xb, xb + rows)
        for h in range(VALUE_HEADS):
            j, hh = h // hpk, h % hpk
            d_f = _rows(P, (V_DIM,), f32)
            nisa.scalar_tensor_tensor(dst=d_f[rr, 0:V_DIM], data=kvq[j][rr, hh * V_DIM:(hh + 1) * V_DIM], op0=nl.multiply,
                                      operand0=nbe[rr, h:h + 1], op1=nl.add, operand1=bv[rr, h, 0:V_DIM])
            d_cast = _rows(P, (V_DIM,), bf16)
            nisa.tensor_copy(dst=d_cast[rr, 0:V_DIM], src=d_f[rr, 0:V_DIM])
            nisa.select_reduce(dst=d_bf[rr, h, 0:V_DIM], predicate=valid_u8[rr, 0:1].broadcast(1, V_DIM),
                               on_true=d_cast[rr, 0:V_DIM], on_false=0.0)
            nisa.tensor_scalar(dst=o_d[rr, h, 0:V_DIM], data=d_f[rr, 0:V_DIM], op0=nl.multiply,
                               operand0=cdot[rr, j:j + 1])
            nisa.tensor_scalar(dst=o_qx[xr, h, 0:V_DIM], data=kvq[j][xr, hh * V_DIM:(hh + 1) * V_DIM], op0=nl.multiply,
                               operand0=e_x[xr, h:h + 1])
        # rank-1 updates (one matmul per key head: its 3 value heads) and the write-back.
        for i in range(rows):
            b = r0 + i
            for j in range(KEY_HEADS):
                outer = nl.ndarray((K_DIM, hpk, V_DIM), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=outer, stationary=km[j][base:base + rows, i, 0:K_DIM],
                               moving=d_bf[base:base + rows, j * hpk:(j + 1) * hpk, 0:V_DIM],
                               tile_position=(base, 0), tile_size=(ROW_BLOCK, P))
                for hh in range(hpk):
                    h = j * hpk + hh
                    nisa.scalar_tensor_tensor(dst=S[i][0:K_DIM, h, 0:V_DIM], data=S[i][0:K_DIM, h, 0:V_DIM],
                                              op0=nl.multiply, operand0=eb[0:K_DIM, h, b:b + 1],
                                              op1=nl.add, operand1=outer[0:K_DIM, hh, 0:V_DIM])
            s_st = S[i]
            if s16:
                s_st = nl.ndarray((K_DIM, VALUE_HEADS, V_DIM), dtype=s_dt, buffer=nl.sbuf)
                nisa.tensor_copy(dst=s_st, src=S[i])
            nisa.dma_copy(dst=st32.ap(pattern=s_pattern, offset=s_off,
                                      scalar_offset=nisa.scalar_load(wr_row[0:1, b:b + 1]), indirect_dim=0),
                          src=s_st, dge_mode=HWDGE, engine=WRITE_QUEUE)

    # ---------------- 5. o = e q^T S + (q^ . k^) D, then the gated RMSNorm ----------------
    o_q = _rows(B, (VALUE_HEADS, V_DIM), f32)
    for t0 in range(0, B, ROW_BLOCK):
        n = min(ROW_BLOCK, B - t0)
        nisa.dma_copy(dst=o_q[t0:t0 + n, 0:VALUE_HEADS, 0:V_DIM],
                      src=o_qx[t0 ^ ROW_BLOCK:(t0 ^ ROW_BLOCK) + n, 0:VALUE_HEADS, 0:V_DIM])
    o_all = _rows(B, (VALUE_HEADS, V_DIM), f32)
    nisa.tensor_tensor(dst=o_all, data1=o_d, data2=o_q, op=nl.add)
    o_bf = _rows(B, (VALUE_HEADS, V_DIM), bf16)  # the reference rounds o to bf16
    nisa.tensor_copy(dst=o_bf, src=o_all)
    o_sq = _rows(B, (VALUE_HEADS, V_DIM), f32)
    nisa.tensor_tensor(dst=o_sq, data1=o_bf, data2=o_bf, op=nl.multiply)
    o_ss = _rows(B, (VALUE_HEADS,), f32)
    nisa.tensor_reduce(dst=o_ss, op=nl.add, data=o_sq, axis=(2,))
    o_rs = _rows(B, (VALUE_HEADS,), f32)
    nisa.activation(dst=o_rs, op=nl.rsqrt, data=o_ss, scale=1.0 / V_DIM, bias=_const_col(B, eps))
    nw = _rows(B, (V_DIM,), f32)
    nisa.dma_copy(dst=nw, src=norm_w.ap(pattern=[[0, B], [1, V_DIM]], offset=0))
    normed = _rows(B, (VALUE_HEADS, V_DIM), bf16)
    nisa.tensor_tensor(dst=normed, data1=o_bf, data2=o_rs.expand_dim(2).broadcast(2, V_DIM), op=nl.multiply)
    wn = _rows(B, (VALUE_HEADS, V_DIM), bf16)
    nisa.tensor_tensor(dst=wn, data1=normed, data2=nw.expand_dim(1).broadcast(1, VALUE_HEADS), op=nl.multiply)
    silu_z = _rows(B, (VW,), f32)
    nisa.activation(dst=silu_z, op=nl.silu, data=z_sb)
    y = _rows(B, (VW,), bf16)
    nisa.tensor_tensor(dst=y, data1=wn.reshape((B, VW)), data2=silu_z, op=nl.multiply)
    y_out = _rows(B, (VW,), bf16)
    nisa.select_reduce(dst=y_out, predicate=valid_u8.broadcast(1, VW), on_true=y, on_false=0.0)
    nisa.dma_copy(dst=out[0:B, c * VW:(c + 1) * VW], src=y_out)


def _rows(rows, rest, dtype, buffer=nl.sbuf):
    """A [rows, *rest] view of a 128-partition tile.

    Every row tile starts at partition 0: the compiler packs a tile of few
    partitions at any quadrant, and an instruction needs its SBUF inputs on
    the same base partition. The cost of an elementwise instruction does not
    depend on the partition count.
    """
    tile = nl.ndarray((P,) + tuple(rest), dtype=dtype, buffer=buffer)
    return tile[(slice(0, rows),) + tuple(slice(0, r) for r in rest)]


def _const_col(rows, value):
    t = _rows(rows, (1,), nl.float32)
    nisa.memset(dst=t, value=float(value))
    return t


def _identity(n):
    """[n, n] fp32 identity."""
    idx = _rows(n, (n,), nl.float32)
    nisa.iota(dst=idx, pattern=[[1, n]], offset=0, channel_multiplier=-1)  # f - p
    ident = _rows(n, (n,), nl.float32)
    nisa.tensor_scalar(dst=ident, data=idx, op0=nl.equal, operand0=0.0)
    return ident


def _slot_masks():
    """[K, 32, 64] bf16 masks of the stationary columns: lo (c == s) and hi (c == s + 32)."""
    idx = nl.ndarray((K_DIM, ROW_BLOCK, 2 * ROW_BLOCK), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=idx, pattern=[[-1, ROW_BLOCK], [1, 2 * ROW_BLOCK]], offset=0, channel_multiplier=0)  # c - s
    m_lo = nl.ndarray((K_DIM, ROW_BLOCK, 2 * ROW_BLOCK), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=m_lo, data=idx, op0=nl.equal, operand0=0)
    m_hi = nl.ndarray((K_DIM, ROW_BLOCK, 2 * ROW_BLOCK), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=m_hi, data=idx, op0=nl.equal, operand0=ROW_BLOCK)
    return m_lo, m_hi


def _row_block_mask(rows):
    """[rows, 32] uint8: p % 32 == s."""
    pidx = _rows(rows, (ROW_BLOCK,), nl.int32)
    nisa.iota(dst=pidx, pattern=[[0, ROW_BLOCK]], offset=0, channel_multiplier=1)
    pm = _rows(rows, (ROW_BLOCK,), nl.int32)
    nisa.tensor_scalar(dst=pm, data=pidx, op0=nl.bitwise_and, operand0=ROW_BLOCK - 1)
    sidx = _rows(rows, (ROW_BLOCK,), nl.int32)
    nisa.iota(dst=sidx, pattern=[[1, ROW_BLOCK]], offset=0, channel_multiplier=0)
    sel = _rows(rows, (ROW_BLOCK,), nl.uint8)
    nisa.tensor_tensor(dst=sel, data1=pm, data2=sidx, op=nl.equal)
    return sel


gdn_decode_jit = nki.jit(gdn_decode_kernel)


# ---------------------------------------------------------------------------
# Torch side: attach the kernel to a Qwen38GatedDeltaNet layer.
# ---------------------------------------------------------------------------

DECODE_KERNEL_ENV = "QWEN38_DECODE_KERNEL"
_SSM_DTYPES = {}  # torch dtype -> kernel name, filled below (torch imports lazily)


def _ssm_dtypes():
    import torch

    if not _SSM_DTYPES:
        _SSM_DTYPES.update({torch.float32: "float32", torch.float16: "float16", torch.bfloat16: "bfloat16"})
    return _SSM_DTYPES
_SHIMS: dict[tuple, object] = {}


def decode_kernel_reject_reason(gdn_layer) -> str | None:
    """Why the fused decode kernel cannot run for this layer, or None."""
    import os

    import torch

    from vllm_neuron import envs
    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    if os.environ.get(DECODE_KERNEL_ENV, "1") == "0":
        return f"{DECODE_KERNEL_ENV}=0"
    if envs.VLLM_NEURON_CPU_MODE:
        return "CPU mode (check the kernel with the NKI simulator instead)"
    if get_logical_nc_config() != 2:
        return "the kernel splits the heads over the 2 physical cores of LNC 2"
    shape = (gdn_layer.nk, gdn_layer.nv, gdn_layer.head_k_dim, gdn_layer.head_v_dim, gdn_layer.blocks)
    if shape != (2 * KEY_HEADS, 2 * VALUE_HEADS, K_DIM, V_DIM, 2):
        return f"per-rank heads {shape} are not (4, 12, 128, 128, 2 blocks)"
    if gdn_layer.conv_kernel != TAPS or gdn_layer.block_width < CORE_W:
        return "conv taps or projection block width"
    if gdn_layer.hidden_size % (P * KC_GROUP):
        return f"hidden size {gdn_layer.hidden_size} is not a multiple of {P * KC_GROUP}"
    if gdn_layer.state_dtypes[0] != torch.bfloat16 or gdn_layer.state_dtypes[1] not in _ssm_dtypes():
        return f"state dtypes {gdn_layer.state_dtypes} are not (bf16, fp32 / fp16 / bf16)"
    return None


def _state_offsets(gdn_layer):
    """(carrier [pages, page_elems] bf16, conv offset, ssm offset) of the layer's state."""
    import torch

    (ci, cdt, cshape, cstride, coff), (si, sdt, sshape, sstride, soff) = gdn_layer.state_cache_layout
    if ci != si:
        raise ValueError("The conv and ssm states of a GDN layer must share one carrier.")
    base = gdn_layer.state_cache_bases[ci]
    if base.dtype != torch.bfloat16:
        raise ValueError(f"The state carrier is {base.dtype}; the decode kernel needs bf16.")
    page = int(cstride[0])
    w = 2 if sdt == torch.float32 else 1  # 16-bit elements per ssm element
    if int(sstride[0]) * w != page:
        raise ValueError("The conv and ssm states have different page strides.")
    conv_offset, ssm_offset = int(coff), w * int(soff)
    if base.numel() % page or conv_offset + int(cshape[1]) * int(cshape[2]) > page \
            or ssm_offset + w * math.prod(sshape[1:]) > page:
        raise ValueError("The state layout does not fit one page row of the carrier.")
    return ci, page, conv_offset, ssm_offset


def _shim(conv_offset: int, ssm_offset: int, page: int, eps: float, ssm_dtype: str = "float32"):
    import hashlib
    import inspect
    import sys

    key = (conv_offset, ssm_offset, page, eps, ssm_dtype)
    shim = _SHIMS.get(key)
    if shim is not None:
        return shim
    digest = hashlib.sha256(inspect.getsource(sys.modules[__name__]).encode()).hexdigest()[:12]

    def trace(x, w_in, conv_w, a_log, dt_bias, norm_w, read_pages, write_pages, valid, state):
        return gdn_decode_kernel(x, w_in, conv_w, a_log, dt_bias, norm_w, read_pages, write_pages,
                                 valid, state, conv_offset, ssm_offset, page, eps, ssm_dtype)

    # Compile caches key an NKI kernel by its name: put the source digest and the constants in it.
    sfx = "" if ssm_dtype == "float32" else f"_{ssm_dtype}"
    name = f"qwen38_gdn_decode_c{conv_offset}_s{ssm_offset}_p{page}{sfx}_{digest}"
    trace.__name__ = trace.__qualname__ = name
    shim = _SHIMS[key] = nki.jit(mode="trace")(trace)
    return shim


def attach_decode_kernel(gdn_layer) -> bool:
    """Run the decode steps of ``gdn_layer`` with the fused kernel when it can. Returns True if attached."""
    reason = decode_kernel_reject_reason(gdn_layer)
    if reason is not None:
        gdn_layer.decode_kernel = None
        gdn_layer.decode_kernel_reject_reason = reason
        return False
    base_index, page, conv_offset, ssm_offset = _state_offsets(gdn_layer)
    shim = _shim(conv_offset, ssm_offset, page, float(gdn_layer.eps), _ssm_dtypes()[gdn_layer.state_dtypes[1]])
    gdn_layer.decode_kernel = _DecodeCall(shim, base_index, page)
    gdn_layer.decode_kernel_reject_reason = None
    return True


class _DecodeCall:
    """``decode_kernel(layer, hidden, meta, valid) -> [B, 1536]`` before o_proj, or None
    for a step of more than 128 rows (the caller then runs the torch path)."""

    STATE_ARG = 9

    def __init__(self, shim, base_index: int, page: int = 0):
        self.shim, self.base_index, self.page = shim, base_index, page

    def __call__(self, layer, hidden_states, meta, valid):
        import torch

        rows = hidden_states.shape[0]
        if rows > P:
            return None
        valid = valid.reshape(rows, 1)
        read = meta["recurrent_state_read_page_ids"][:, :1].to(torch.int32)
        write = meta["recurrent_state_write_page_ids"][:, -1:].to(torch.int32)
        # A padded row reads row 0's page (finite; see the kernel docstring) and writes
        # the null page 0.
        read = torch.where(valid, read, read[:1].expand_as(read)).contiguous()
        write = torch.where(valid, write, torch.zeros_like(write)).contiguous()
        state = layer.state_cache_bases[self.base_index]
        x = hidden_states.to(layer.dtype).contiguous()
        vf = valid.to(torch.float32).contiguous()
        args = (x, layer.in_proj_weight, layer.conv1d_weight, layer.A_log, layer.dt_bias,
                layer.norm_weight, read, write, vf, state)
        out, _ = _call(self.shim, {self.STATE_ARG: 1}, args)
        return out


def _call(shim, aliases, args):
    from libtorch_neuronx_lite.nki.nki_hop import nki_kernel_wrapper, wrap_nki

    caller = wrap_nki(shim)[2]
    return nki_kernel_wrapper(
        kernel_idx=caller.kernel_idx,
        grid=caller.grid,
        backend_config="",
        operand_output_aliases=aliases,
        args=args,
        arg_names=caller.kernel_arg_names,
        constant_args_key=-1,
    )


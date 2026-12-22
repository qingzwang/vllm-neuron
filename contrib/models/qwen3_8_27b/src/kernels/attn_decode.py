# SPDX-License-Identifier: Apache-2.0
"""NKI decode attention for Qwen3.8 full-attention layers on one TP rank.

Per rank (TP 4): one KV head and 6 query heads of head_dim 256, paged KV with
blocks of 1024 tokens. With LNC 2 the two physical cores split the rows.

Why not nkilib ``attention_tkg``: for head_dim > 128 it cannot use its QK-swap
path, so it transposes every K tile on the PE (and copies it out of PSUM on the
Scalar and Vector engines), and it always reads the whole max_model_len window.
At 128 rows that is ~5.5 ms per layer.

Cache layout (``K_SUB`` = 512): the K cache stores each 512-token half-block
transposed, ``[d 256, 512 tokens]``, so K arrives with d on the partitions. The V
cache is in natural ``[tokens, d]`` order; V tile ``t`` of a block holds tokens
``8 p + t`` on partition ``p`` (one 4 KB run per partition). The segmented
prefill kernel reads this K layout with ``k_pre_transposed``.

Rows are processed in groups of 16. Row ``i`` of a group (``quad = i % 4``,
``slot = i // 4``) owns partitions ``32 quad + 8 slot + h`` for its 6 heads, so
a group's ``Q^T [d, 128]`` is one stationary operand and its softmax state
(running max, sum, ``O [128, 256]``) lives on the 128 partitions. Two dynamic
loops (``nl.fori_loop``) walk the blocks:

1. Shared blocks: the leading blocks that every valid row of the batch holds
   (a common prefix in the prefix cache), all full. Each block is loaded once
   per core and serves every group: QK with the whole ``Q^T`` as the stationary,
   ``K^T`` as the moving operand (512 columns per matmul), softmax straight from
   PSUM, PV with ``P^T`` (8 PE transposes) as the stationary and V as the moving
   operand.
2. Own blocks, one loop per core up to its longest row (a body walks every group
   and slot): per slot (4 rows, one per PE column quadrant) each row's QK lands on
   its quadrant. Partitions of other
   slots, head padding and tokens past the row's length get a ``NEG`` penalty,
   which keeps their running max (``alpha = 1``) and gives them ``p = 0``.

The caller (``attn_decode``) computes the loop bounds and block lists, writes the
new token's K/V into the cache first, and gives every row ``lens >= 1``.
"""

from __future__ import annotations

import math

import nki
import nki.isa as nisa
import nki.language as nl

P = 128
D = 256
NDT = D // P  # d tiles
HQ = 6  # query heads per KV head (per rank)
BLK = 1024  # tokens per KV block
K_SUB = 512  # tokens per transposed K sub-block
NSUB = BLK // K_SUB
VT = BLK // P  # 128-token V tiles per block
GROUP = 16  # rows per partition group
QUAD = 32  # partitions per PE column quadrant
SLOT_W = 8  # partitions per row inside a quadrant (6 heads + 2 padding)
NEG = -1.0e9  # penalty of a masked position
M_INIT = -3.0e4  # initial running max: above any masked score, below any real one
HWDGE = nisa.dge_mode.hwdge
K_QUEUE = nisa.engine.sync
V_QUEUE = nisa.engine.scalar
SHARED_UNROLL = 4  # shared blocks per loop iteration


def kernel_assert(condition: bool, text: str) -> None:
    assert condition, f"[NCC_INKI016] Kernel validation exception: {text}"


def attn_decode_kernel(q, k_cache, v_cache, own_table, lens, n_shared, shared_ids, own_counts):
    """Decode attention. Returns ``out [B, 6, 256]`` bf16 (softmax-normalized, before the gate).

    Args:
        q: [B, 6, 256] bf16 queries, normed, roped and pre-scaled by 1/16.
        k_cache: the K cache carrier, N blocks of [2, 256, 512] bf16 (any shape, contiguous).
        v_cache: the V cache carrier, N blocks of [1024, 256] bf16.
        own_table: [NB, B] int32, block j of row b (transposed table, ids >= 0). Past a
            row's last block, any finite block (the caller repeats the last one).
        lens: [B, 1] int32 tokens to attend per row, >= 1.
        n_shared: [1, 4] int32 ``[n, n // U, n % U, (n // U) * U]``, ``U = SHARED_UNROLL``, for the
            ``n`` leading blocks shared by all rows (full blocks).
        shared_ids: [1, NB] int32 ids of those blocks.
        own_counts: [1, 2] int32 per core: own blocks after the shared ones, up to the
            longest row. Must be equal for the two cores (else the kernel hangs).
    """
    B = q.shape[0]
    NB = own_table.shape[0]
    kernel_assert(tuple(q.shape[1:]) == (HQ, D), f"q must be [B, {HQ}, {D}]")
    kernel_assert(B % 8 == 0, "rows must be a multiple of 8 (4 per core)")
    kernel_assert(own_table.shape[1] == B, "own_table must be [NB, B]")
    total = math.prod(k_cache.shape)
    kernel_assert(total % (BLK * D) == 0 and math.prod(v_cache.shape) == total, "cache carriers")
    n_blocks = total // (BLK * D)
    kc = k_cache.reshape((n_blocks, BLK * D))
    vc = v_cache.reshape((n_blocks, BLK * D))

    n_prg = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    kernel_assert(n_prg in (1, 2), "the grid must be 1 or 2")
    out = nl.ndarray((B, HQ, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    rows = B // 2
    groups_per_core = -(-rows // GROUP)
    kernel_assert(tuple(own_counts.shape) == (1, 2), "own_counts must be [1, 2]")
    cores = [nl.program_id(0)] if n_prg == 2 else [0, 1]
    for c in cores:
        _core(c, rows, groups_per_core, NB, q, kc, vc, own_table, lens, n_shared, shared_ids,
              own_counts, out)
    return out


def _part(i):
    return QUAD * (i % 4) + SLOT_W * (i // 4)


def _safe_ids(ids, n, n_blocks):
    """Copy DMA'd block ids through the Vector engine (clamped to the cache) before a
    ``scalar_load`` reads them into a register. In the served model a register load that
    directly follows the id DMA read stale SBUF (leftovers of other layers) and the gather
    faulted out-of-bound; an engine op on the DMA result is ordered after it."""
    out = nl.ndarray(ids.shape, dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=out[0:1, 0:n], data=ids[0:1, 0:n], op0=nl.maximum, operand0=0,
                       op1=nl.minimum, operand1=n_blocks - 1, engine=nisa.engine.vector)
    return out


def _load_block(kc, vc, id_ap, kt, v):
    nisa.dma_copy(
        dst=kt,
        src=kc.ap(pattern=[[K_SUB, P], [P * K_SUB, NDT], [D * K_SUB, NSUB], [1, K_SUB]], offset=0,
                  scalar_offset=id_ap, indirect_dim=0),
        dge_mode=HWDGE, engine=K_QUEUE,
    )
    nisa.dma_copy(
        dst=v,
        src=vc.ap(pattern=[[VT * D, P], [D, VT], [1, D]], offset=0, scalar_offset=id_ap, indirect_dim=0),
        dge_mode=HWDGE, engine=V_QUEUE,
    )


def _softmax_pv(s_src, state, mm_rows, f32=nl.float32, bf16=nl.bfloat16):
    """Online-softmax update of one block. ``s_src``: the [128, 1024] scores (one tile,
    or one tile per K sub-block). ``mm_rows``: list of (c0, width, v) for the PV matmuls."""
    m, lsum, O = state
    mx = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    if isinstance(s_src, list):
        mxs = nl.ndarray((P, NSUB), dtype=f32, buffer=nl.sbuf)
        for sb, t in enumerate(s_src):
            nisa.tensor_reduce(dst=mxs[0:P, sb:sb + 1], op=nl.maximum, data=t, axis=(1,))
        nisa.tensor_reduce(dst=mx, op=nl.maximum, data=mxs, axis=(1,))
    else:
        nisa.tensor_reduce(dst=mx, op=nl.maximum, data=s_src, axis=(1,))
    m_new = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=m_new, data1=m, data2=mx, op=nl.maximum)
    neg_m = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=neg_m, data=m_new, op0=nl.multiply, operand0=-1.0)
    alpha = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=alpha, op=nl.exp, data=m, bias=neg_m)
    nisa.tensor_copy(dst=m, src=m_new)
    p_bf = nl.ndarray((P, BLK), dtype=bf16, buffer=nl.sbuf)
    rsum = nl.ndarray((P, NSUB), dtype=f32, buffer=nl.sbuf)
    srcs = s_src if isinstance(s_src, list) else [s_src[0:P, sb * K_SUB:(sb + 1) * K_SUB] for sb in range(NSUB)]
    for sb, t in enumerate(srcs):
        nisa.activation_reduce(dst=p_bf[0:P, sb * K_SUB:(sb + 1) * K_SUB], op=nl.exp, data=t, reduce_op=nl.add,
                               reduce_res=rsum[0:P, sb:sb + 1], bias=neg_m)
    rs = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=rs, op=nl.add, data=rsum, axis=(1,))
    nisa.scalar_tensor_tensor(dst=lsum, data=lsum, op0=nl.multiply, operand0=alpha, op1=nl.add, operand1=rs)

    # P^T: 8 transposes into one PSUM bank. Tile t holds tokens 8 p + t (the V layout).
    pt_ps = nl.ndarray((P, VT, P), dtype=bf16, buffer=nl.psum)
    for t in range(VT):
        nisa.nc_transpose(dst=pt_ps[0:P, t, 0:P], data=p_bf[0:P, t:BLK:VT])
    pT = nl.ndarray((P, VT, P), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pT, src=pt_ps, engine=nisa.engine.scalar)

    o_ps = nl.ndarray((P, D), dtype=f32, buffer=nl.psum)
    for c0, w, v in mm_rows:
        for t in range(VT):
            if w == P:
                nisa.nc_matmul(dst=o_ps, stationary=pT[0:P, t, 0:P], moving=v[0:P, t, 0:D], accumulate=(t > 0))
            else:
                nisa.nc_matmul(dst=o_ps[c0:c0 + w, 0:D], stationary=pT[0:P, t, c0:c0 + w],
                               moving=v[0:P, t, 0:D], tile_position=(0, c0), tile_size=(P, w),
                               accumulate=(t > 0))
    nisa.scalar_tensor_tensor(dst=O, data=O, op0=nl.multiply, operand0=alpha, op1=nl.add, operand1=o_ps)


def _core(c, R, G, NB, q, kc, vc, own_table, lens, n_shared, shared_ids, own_counts, out):
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    r0 = c * R

    # ---- loop bounds ----
    # n_shared: [count, count // U, count % U, (count // U) * U], U = SHARED_UNROLL
    nsh_sb = nl.ndarray((1, 4), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=nsh_sb, src=n_shared[0:1, 0:4])
    cnt_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=own_counts[0:1, c:c + 1])
    nsh_f = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)  # n_shared on every partition
    nsh_i = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=nsh_i, src=n_shared.ap(pattern=[[0, P], [1, 1]], offset=0))
    nisa.tensor_copy(dst=nsh_f, src=nsh_i)

    # ---- constants ----
    iota_t = nl.ndarray((P, BLK), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=iota_t, pattern=[[1, BLK]], offset=0, channel_multiplier=0)
    pidx = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=pidx, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    pslot = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pslot, data=pidx, op0=nl.right_shift, operand0=3, op1=nl.bitwise_and, operand1=3)
    pslot_f = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pslot_f, src=pslot)

    # ---- per group: Q^T, lengths, softmax state ----
    groups = []
    for g in range(G):
        g0 = g * GROUP
        n_rows = min(GROUP, R - g0)
        X = nl.ndarray((P, D), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=X, value=0.0)
        L = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
        nisa.memset(dst=L, value=0)
        for i in range(n_rows):
            p0, r = _part(i), r0 + g0 + i
            nisa.dma_copy(dst=X[p0:p0 + HQ, 0:D], src=q[r, 0:HQ, 0:D])
            nisa.dma_copy(dst=L[p0:p0 + HQ, 0:1], src=lens.ap(pattern=[[0, HQ], [1, 1]], offset=r))
        QT = nl.ndarray((P, NDT, P), dtype=bf16, buffer=nl.sbuf)
        for dt in range(NDT):
            t_ps = nl.ndarray((P, P), dtype=bf16, buffer=nl.psum)
            nisa.nc_transpose(dst=t_ps, data=X[0:P, dt * P:(dt + 1) * P])
            nisa.tensor_copy(dst=QT[0:P, dt, 0:P], src=t_ps)
        Lf = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=Lf, src=L)
        # 1 - thr per slot, thr = the row's length on the slot's partitions, else 0.
        one_m_thr = []
        for s in range(n_rows // 4):
            in_slot = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=in_slot, data=pslot_f, op0=nl.equal, operand0=float(s))
            thr = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=thr, data1=Lf, data2=in_slot, op=nl.multiply)
            omt = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=omt, data=thr, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
            one_m_thr.append(omt)
        m = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=m, value=M_INIT)
        lsum = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=lsum, value=0.0)
        O = nl.ndarray((P, D), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=O, value=0.0)
        groups.append(dict(g0=g0, n_rows=n_rows, QT=QT, one_m_thr=one_m_thr, state=(m, lsum, O)))

    # ---- 1. shared blocks: one load per block for all groups, SHARED_UNROLL blocks per
    # iteration (their loads go out together), then the remainder one at a time ----
    def shared_step(kt, v):
        for grp in groups:
            s_ps = [nl.ndarray((P, K_SUB), dtype=f32, buffer=nl.psum) for _ in range(NSUB)]
            for sb in range(NSUB):
                for dt in range(NDT):
                    nisa.nc_matmul(dst=s_ps[sb], stationary=grp["QT"][0:P, dt, 0:P], moving=kt[0:P, dt, sb, 0:K_SUB],
                                   accumulate=(dt > 0))
            _softmax_pv(s_ps, grp["state"], [(0, P, v)])

    sh_col = shared_ids.reshape((NB, 1))

    def shared_body(base, n):
        # One id per DMA, indexed along dim 0 (like the own-block ids). The former single
        # DMA of n ids with indirect_dim=1 faulted (out-of-bound) in the served model.
        sid = nl.ndarray((1, SHARED_UNROLL), dtype=i32, buffer=nl.sbuf)
        for u in range(n):
            nisa.dma_copy(dst=sid[0:1, u:u + 1], src=sh_col.ap(pattern=[[1, 1], [1, 1]], offset=0,
                                                               scalar_offset=base + u, indirect_dim=0))
        sidc = _safe_ids(sid, n, kc.shape[0])
        blocks = []
        for u in range(n):
            kt = nl.ndarray((P, NDT, NSUB, K_SUB), dtype=kc.dtype, buffer=nl.sbuf)
            v = nl.ndarray((P, VT, D), dtype=kc.dtype, buffer=nl.sbuf)
            # The id goes through a register (scalar_load: an engine read the compiler orders
            # after the id DMA). An SBUF scalar_offset read by the ACT DMA queue could race
            # the id DMA and gather with stale SBUF data (out-of-bounds in the full model).
            _load_block(kc, vc, nisa.scalar_load(sidc[0:1, u:u + 1]), kt, v)
            blocks.append((kt, v))
        for kt, v in blocks:
            shared_step(kt, v)

    nl.fori_loop(0, nisa.scalar_load(nsh_sb[0:1, 1:2]),
                 lambda i: shared_body(i * SHARED_UNROLL, SHARED_UNROLL), unroll=False)
    nl.fori_loop(0, nisa.scalar_load(nsh_sb[0:1, 2:3]),
                 lambda i: shared_body(i + nisa.scalar_load(nsh_sb[0:1, 3:4]), 1), unroll=False)

    # ---- 2. own blocks: one loop per core up to its longest row; a body walks every
    # group and slot, so the DMA/compute pipeline fills once per 16 slot steps ----
    jf = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)  # block index of the iteration
    nisa.tensor_copy(dst=jf, src=nsh_f)

    def own_body(i):
        j = i + nisa.scalar_load(nsh_sb[0:1, 0:1])
        ids = nl.ndarray((1, R), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ids, src=own_table.ap(pattern=[[own_table.shape[1], 1], [1, R]], offset=r0,
                                                scalar_offset=j, indirect_dim=0))
        ids = _safe_ids(ids, R, kc.shape[0])
        for grp in groups:
            g0, n_rows = grp["g0"], grp["n_rows"]
            for s in range(n_rows // 4):
                kts, vs = [], []
                for qd in range(4):
                    r = g0 + 4 * s + qd
                    kt = nl.ndarray((P, NDT, NSUB, K_SUB), dtype=kc.dtype, buffer=nl.sbuf)
                    v = nl.ndarray((P, VT, D), dtype=kc.dtype, buffer=nl.sbuf)
                    _load_block(kc, vc, nisa.scalar_load(ids[0:1, r:r + 1]), kt, v)
                    kts.append(kt)
                    vs.append(v)
                s_ps = [nl.ndarray((P, K_SUB), dtype=f32, buffer=nl.psum) for _ in range(NSUB)]
                for qd, kt in enumerate(kts):
                    c0 = QUAD * qd
                    for sb in range(NSUB):
                        for dt in range(NDT):
                            nisa.nc_matmul(dst=s_ps[sb][c0:c0 + QUAD, 0:K_SUB],
                                           stationary=grp["QT"][0:P, dt, c0:c0 + QUAD],
                                           moving=kt[0:P, dt, sb, 0:K_SUB], tile_position=(0, c0),
                                           tile_size=(P, QUAD), accumulate=(dt > 0))
                # pen = relu(t + 1024 j + 1 - thr): exactly 0 for a valid token, >= 1 else.
                pb = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=pb, data=jf, op0=nl.multiply, operand0=float(BLK), op1=nl.add,
                                          operand1=grp["one_m_thr"][s])
                pen = nl.ndarray((P, BLK), dtype=bf16, buffer=nl.sbuf)
                nisa.activation(dst=pen, op=nl.relu, data=iota_t, bias=pb)
                S = nl.ndarray((P, BLK), dtype=f32, buffer=nl.sbuf)
                for sb in range(NSUB):
                    cs = slice(sb * K_SUB, (sb + 1) * K_SUB)
                    nisa.scalar_tensor_tensor(dst=S[0:P, cs], data=pen[0:P, cs], op0=nl.multiply, operand0=NEG,
                                              op1=nl.add, operand1=s_ps[sb])
                _softmax_pv(S, grp["state"], [(QUAD * qd, QUAD, vs[qd]) for qd in range(4)])
        nisa.tensor_scalar(dst=jf, data=jf, op0=nl.add, operand0=1.0)

    nl.fori_loop(0, nisa.scalar_load(cnt_sb[0:1, 0:1]), own_body, unroll=False)

    # ---- out = O / l ----
    for grp in groups:
        m, lsum, O = grp["state"]
        lsafe = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=lsafe, data=lsum, op0=nl.maximum, operand0=1e-30)
        inv = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.reciprocal(dst=inv, data=lsafe)
        o_bf = nl.ndarray((P, D), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=o_bf, data=O, op0=nl.multiply, operand0=inv)
        for i in range(grp["n_rows"]):
            p0 = _part(i)
            nisa.dma_copy(dst=out[r0 + grp["g0"] + i, 0:HQ, 0:D], src=o_bf[p0:p0 + HQ, 0:D])


attn_decode_jit = nki.jit(attn_decode_kernel)


# ---------------------------------------------------------------------------
# Torch side.
# ---------------------------------------------------------------------------

_SHIM = None


def _shim():
    global _SHIM
    if _SHIM is None:
        import hashlib
        import inspect
        import sys

        digest = hashlib.sha256(inspect.getsource(sys.modules[__name__]).encode()).hexdigest()[:12]

        def trace(q, k_cache, v_cache, own_table, lens, n_shared, shared_ids, own_counts):
            return attn_decode_kernel(q, k_cache, v_cache, own_table, lens, n_shared, shared_ids, own_counts)

        # Compile caches key an NKI kernel by its name: put the source digest in it.
        trace.__name__ = trace.__qualname__ = f"qwen38_attn_decode_{digest}"
        _SHIM = nki.jit(mode="trace")(trace)
    return _SHIM


def prepare():
    """Build the kernel shim (reads this module's source: call it outside a traced region)."""
    _shim()


def schedule(table, lens, valid):
    """Loop bounds and block lists of the kernel (torch, traceable).

    Args:
        table: [B, NB] int32 block ids (>= 0).
        lens: [B] int32 tokens per row (>= 1).
        valid: [B] bool, False for a padded row.
    Returns:
        own_table [NB, B], n_shared [1, 4], shared_ids [1, NB], own_counts [1, 2] (int32).
    """
    import torch

    B, NB = table.shape
    dev = table.device
    # Clamp: a padded row can carry any position; the loops must stay inside the table.
    lens = lens.to(torch.int64).clamp(1, NB * BLK)
    nblk = (lens + BLK - 1) // BLK  # [B]
    # Shared: leading blocks equal across the valid rows and full for every valid row.
    first = torch.argmax(valid.to(torch.int32))
    ref = table.index_select(0, first.view(1)).view(NB)  # [NB] (no data-dependent int)
    same = (table == ref.unsqueeze(0)) | ~valid.unsqueeze(1)  # [B, NB]
    min_len = torch.where(valid, lens, torch.full_like(lens, NB * BLK)).min()
    full = (torch.arange(NB, device=dev) + 1) * BLK <= min_len
    shared = same.all(0) & full
    n_shared = torch.cumprod(shared.to(torch.int32), 0).sum().to(torch.int32)
    # Own blocks after the shared ones, up to the longest row. Both cores run the same
    # count: with different trip counts on the two cores of an LNC 2 pair the kernel
    # hangs on hardware (seen with a core of padded rows).
    own = (nblk.amax() - n_shared).clamp_min(0).to(torch.int32)
    own_counts = own.view(1).expand(2)
    # Past a row's last block, repeat it (finite data, masked by the length).
    j = torch.arange(NB, device=dev).unsqueeze(0)
    last = (nblk - 1).clamp(0, NB - 1).unsqueeze(1)
    own_tab = torch.gather(table, 1, torch.minimum(j.expand(B, NB), last))
    u = SHARED_UNROLL
    n_sh = torch.stack([n_shared, n_shared // u, n_shared % u, (n_shared // u) * u]).view(1, 4).to(torch.int32)
    return (own_tab.t().contiguous().to(torch.int32), n_sh,
            ref.view(1, NB).to(torch.int32).contiguous(), own_counts.view(1, 2).contiguous())


def attn_decode(q, k_cache, v_cache, table, lens, valid):
    """``q [B, 6, 256]`` (normed, roped, pre-scaled) -> ``[B, 6, 256]``. See the module docstring.

    ``table [B, NB]`` int32 (>= 0), ``lens [B]`` int32 (>= 1), ``valid [B]`` bool.
    """
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    own_table, n_shared, shared_ids, own_counts = schedule(table, lens, valid)
    return wrap_nki(_shim())[2](q, k_cache, v_cache, own_table, lens.view(-1, 1).to(table.dtype).contiguous(),
                                n_shared, shared_ids, own_counts)


def kernel_supports(rows: int, heads: int, head_dim: int, kv_heads: int, block_size: int) -> bool:
    return rows % 8 == 0 and heads == HQ and head_dim == D and kv_heads == 1 and block_size % BLK == 0

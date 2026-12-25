# SPDX-License-Identifier: Apache-2.0
"""One 16K piece of a finished prompt's FP8 records: from the prefill's stores of all ranks into every rank's kv_stage.

A rank contributes its rows of the piece's 32 pages, the eight regions side by side: [32, W] 16-bit words. ``regions`` holds
(first column, width, whole, program) of each. Of page k, chip c holds block s = 16 k + c, and its rank t the item 4 s + t of
a compressed region (``whole`` false), or all of index tile s (then taken from rank t = k % 4, which spreads the reads).

After an all-gather over the 64 ranks every region is a reorder through SBUF. ``offs`` int32 [1, 8]: the first item of the
piece in each region, in the stage's rows of 64 bytes. The two programs of a rank split the regions."""
import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

_HW = {"dge_mode": nisa.dge_mode.hwdge}


def _stage32(t):
    n = 1
    for d in t.shape:
        n *= d
    return t.reshape((n,)).view(nl.bfloat16).reshape((n // 64, 32))


@nki.jit
def handoff_kernel(local, offs, kv_stage, world_cells, regions, tp):
    K, W = local.shape
    R = len(world_cells[0])
    cpn = R // tp
    st = _stage32(kv_stage)
    wg = ncc.ReplicaGroup([list(c) for c in world_cells])
    allg = nl.ndarray((R * K, W), dtype=local.dtype, buffer=nl.shared_hbm, name="ho_all")
    ncc.all_gather(srcs=[local], dsts=[allg], replica_group=wg, collective_dim=0)
    prg = nl.program_id(0)
    lh = nl.ndarray((1, len(regions)), dtype=nl.int32, buffer=nl.sbuf, name="ho_offs")
    nisa.dma_copy(dst=lh, src=offs)
    maxw = max(r[1] for r in regions)
    bufs = [nl.ndarray((R, maxw), dtype=local.dtype, buffer=nl.sbuf, name=f"ho_b{i}") for i in range(2)]
    n = 0
    for j, (col0, w, whole, core) in enumerate(regions):
        if core != prg:
            continue
        t = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"ho_o{j}")
        nisa.tensor_scalar(dst=t, data=lh[0:1, j:j + 1], op0=nl.add, operand0=0)
        b = nisa.scalar_load(t)
        for k in range(K):
            buf = bufs[n % 2]
            n += 1
            if not whole:  # items 64 k + r <- rank r's page k
                nisa.dma_copy(dst=buf[0:R, 0:w], src=allg.ap(pattern=[[K * W, R], [1, w]], offset=k * W + col0),
                              name=f"ho_ld{j}_{k}")
                nisa.dma_copy(dst=st.ap(pattern=[[w, R], [1, w]], offset=k * R * w, scalar_offset=b, indirect_dim=0),
                              src=buf[0:R, 0:w], name=f"ho_st{j}_{k}", **_HW)
            else:  # tiles 16 k + c <- rank 4 c + k % 4's page k
                nisa.dma_copy(dst=buf[0:cpn, 0:w],
                              src=allg.ap(pattern=[[tp * K * W, cpn], [1, w]], offset=((k % tp) * K + k) * W + col0),
                              name=f"ho_ld{j}_{k}")
                nisa.dma_copy(dst=st.ap(pattern=[[w, cpn], [1, w]], offset=k * cpn * w, scalar_offset=b,
                                        indirect_dim=0), src=buf[0:cpn, 0:w], name=f"ho_st{j}_{k}", **_HW)
    return kv_stage

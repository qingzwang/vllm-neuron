# SPDX-License-Identifier: Apache-2.0
"""Decoder-tail indexer of the candidate-source layer (L20) over the whole ratio-1 index-key cache (NKI, LNC2).

For the tail rows (<= 128, one query tile; `ngroups` groups of 8 real rows) and the keys [Kp, 128] bf16:
  score(q, k) = sum_h w[q, h] relu(q_h . k) (w pre-multiplied by sqrt(128): the scoring helpers scale by 1/sqrt(128)),
  keys beyond the row's bound masked to -inf;
  (1) per key segment of SEG keys: the top-512 scores of each row (GpSimd top-k over the BF16 scores);
  (2) the block maxima (blocks of 8 keys; the block holding the row's last visible key forced to +BIG, as
      model.select_candidate_blocks), then per block segment the top-2048 blocks.
The final merges (top-512 of the NS x 512 segment winners, top-2048 of the block winners) run outside (small).

Program p takes the key segments s = p, p + 2, ...; its block maxima go to a private scratch in its own segment
order (block segment = BSEG blocks of its segments; the global block id is recovered outside).
Outputs, the tiles of the top-k calls (row r on partitions 16 r ... 16 r + 15):
  kv [128 ngroups, NS 32] bf16, ki i32 (top-k snake index inside the segment),
  bv [128 ngroups, 2 NBS 128] bf16, bi i32 (program p at columns [p NBS 128, ...)).
"""
import nki.isa as nisa
import nki.language as nl

P_MAX = 128
NUM_HEADS = 32
HEAD_DIM = 128
KEY_TILE_SIZE = 4096

F32, I32, BF16, U32 = nl.float32, nl.int32, nl.bfloat16, nl.uint32
TOPK = 512
TOPB = 2048
BS = 8
BIG = 3.0e38
KCH = 128  # keys a transpose
KDMA = 1024  # keys a DMA


def geometry(Kp):
    """SEG (power of 2, 4096..32768, divides Kp), NS, SB = SEG / 8, n0 (segments of program 0), BSEG, NBS."""
    seg = 32768
    while seg > KEY_TILE_SIZE and (Kp % seg or Kp // seg < 2):  # >= 2 segments: a fori_loop runs at least once
        seg //= 2
    assert Kp % seg == 0 and seg >= KEY_TILE_SIZE and Kp // seg >= 2, Kp
    ns = Kp // seg
    sb = seg // BS
    n0 = (ns + 1) // 2
    bseg = sb * min(max(1, 32768 // sb), max(n0, -(-TOPB // sb)))  # >= TOPB blocks (the unused part stays -inf)
    nbs = -(-(n0 * sb) // bseg)
    return seg, ns, sb, n0, bseg, nbs


def _sb(shape, dtype=F32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _snake_topk(src_hbm, row_stride, col0, n, k, grp, vals, idx, tag, scalar_offset=None):
    """Rows [8 grp, 8 grp + 8) of src_hbm columns [col0, col0 + n) -> snake SBUF (partition 16 g + c: row 8 grp + g,
    columns [c n / 16, (c + 1) n / 16)) -> nisa.topk (k = vals free size)."""
    w = n // 16
    sn = nl.ndarray((P_MAX, w), dtype=BF16, buffer=nl.sbuf)
    kw = dict(scalar_offset=scalar_offset, indirect_dim=1) if scalar_offset is not None else {}
    nisa.dma_copy(dst=sn, src=src_hbm.ap(pattern=[[row_stride, 8], [w, 16], [1, w]],
                                         offset=grp * 8 * row_stride + col0, **kw),
                  dge_mode=nisa.dge_mode.hwdge, name=f"{tag}_snake")
    nisa.topk(val_dst=vals, idx_dst=idx, src=sn, n=n)

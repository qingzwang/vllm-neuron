# SPDX-License-Identifier: Apache-2.0
"""The head: final norm, LM head over the vocabulary shards of all ranks, a token for each row.

Greedy rows take the arg-max. Sampled rows take the arg-max of logits / T + Gumbel noise, which is a draw from
softmax(logits / T); the noise is a hash of (row key, token id), so it does not depend on the slot or the rank."""

import nki.isa as nisa
import nki.language as nl

from deepseek_v41_neuron.gk.nk import mtp_greedy_tail as T_
from deepseek_v41_neuron.gk.nk import TiledRange
from deepseek_v41_neuron.gk.nk import div_ceil

P_MAX, F_MAX = T_.P_MAX, T_.F_MAX
_MIX_C1, _MIX_C2 = 0x05EBCA6B, 0x42B2AE35


def _mix31_inplace(h, rows, cols):
    """sampling._mix on a [rows, cols] int32 tile of 31-bit values, in place: h ^= h >> 16;
    h = (h * C1) & 0x7FFFFFFF; h ^= h >> 13; h = (h * C2) & 0x7FFFFFFF; h ^= h >> 16. The products wrap mod 2**32 on
    the Vector engine; the 31-bit mask is a left then a (logical) right shift."""
    t = nl.ndarray((P_MAX, cols), dtype=nl.int32, buffer=nl.sbuf)
    for sh, c in ((16, _MIX_C1), (13, _MIX_C2), (16, None)):
        nisa.tensor_scalar(dst=t[0:rows, 0:cols], data=h[0:rows, 0:cols], op0=nl.right_shift, operand0=sh)
        nisa.tensor_tensor(dst=h[0:rows, 0:cols], data1=h[0:rows, 0:cols], data2=t[0:rows, 0:cols], op=nl.bitwise_xor)
        if c is not None:
            nisa.tensor_scalar(dst=h[0:rows, 0:cols], data=h[0:rows, 0:cols], op0=nl.multiply, operand0=c)
            nisa.tensor_scalar(dst=h[0:rows, 0:cols], data=h[0:rows, 0:cols], op0=nl.left_shift, operand0=1)
            nisa.tensor_scalar(dst=h[0:rows, 0:cols], data=h[0:rows, 0:cols], op0=nl.right_shift, operand0=1)


def gumbel_scores(logits_sb, rows: int, cols: int, col0: int, sample: dict):
    """The scores to take the arg-max of, on this program's columns: logits * inv + G for
    sampled rows (neg = -1), logits for greedy rows (inv = 1, neg = 0), padded ids -inf (colbias), with
    G = gumbel_noise(row_key, id) = -log(-log(u)), u = ((mix(key ^ mix(id ^ salt)) & 0x7FFFFF) + 0.5) / 2**23.
    ``sample``: colhash [1, V_s] int32 = mix(id ^ salt) and colbias [1, V_s] fp32 of this rank's ids (resident),
    keys [rows, 1] int32 = sampling.row_keys(folded seed, position), inv / neg [rows, 1] fp32 (per step)."""
    # colhash / colbias are resident pre-replicated to [P_MAX, V_s] (a partition-broadcast DMA is per-element
    # descriptors): plain contiguous rows
    h = nl.ndarray((P_MAX, cols), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=h[0:rows, 0:cols], src=sample["colhash"][0:rows, col0:col0 + cols])
    bias = nl.ndarray((P_MAX, cols), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bias[0:rows, 0:cols], src=sample["colbias"][0:rows, col0:col0 + cols])
    key = nl.ndarray((P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=key[0:rows, 0:1], src=sample["keys"][0:rows, 0:1])
    inv = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=inv[0:rows, 0:1], src=sample["inv"][0:rows, 0:1])
    neg = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=neg[0:rows, 0:1], src=sample["neg"][0:rows, 0:1])
    # the row key over the columns: a stride-0 engine read of the [rows, 1] key (a per-partition tensor_scalar operand
    # must be fp32; a free-dim broadcast DMA is per-element descriptors)
    nisa.tensor_tensor(dst=h[0:rows, 0:cols], data1=h[0:rows, 0:cols], data2=key[0:rows, 0:1].broadcast(1, cols),
                       op=nl.bitwise_xor)
    _mix31_inplace(h, rows, cols)
    # low 23 bits -> u in (0, 1) -> -log(u) > 0 -> l2 = log(-log(u)); G = -l2
    nisa.tensor_scalar(dst=h[0:rows, 0:cols], data=h[0:rows, 0:cols], op0=nl.left_shift, operand0=9)
    nisa.tensor_scalar(dst=h[0:rows, 0:cols], data=h[0:rows, 0:cols], op0=nl.right_shift, operand0=9)
    u = nl.ndarray((P_MAX, cols), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=u[0:rows, 0:cols], src=h[0:rows, 0:cols])
    nisa.tensor_scalar(dst=u[0:rows, 0:cols], data=u[0:rows, 0:cols], op0=nl.add, operand0=0.5,
                       op1=nl.multiply, operand1=1.0 / 8388608.0)
    l1 = nl.ndarray((P_MAX, cols), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=l1[0:rows, 0:cols], op=nl.log, data=u[0:rows, 0:cols])
    nisa.activation(dst=u[0:rows, 0:cols], op=nl.log, data=l1[0:rows, 0:cols], scale=-1.0)
    lt = nl.ndarray((P_MAX, cols), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lt[0:rows, 0:cols], data=logits_sb[0:rows, 0:cols], op0=nl.multiply,
                       operand0=inv[0:rows, 0:1])
    score = nl.ndarray((P_MAX, cols), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=score[0:rows, 0:cols], data=u[0:rows, 0:cols], op0=nl.multiply,
                              operand0=neg[0:rows, 0:1], op1=nl.add, operand1=lt[0:rows, 0:cols])
    nisa.tensor_tensor(dst=score[0:rows, 0:cols], data1=score[0:rows, 0:cols], data2=bias[0:rows, 0:cols], op=nl.add)
    return score


def dsv41_head_tail(hidden_states, gamma, lm_head_weight_t, vocab_base, vocab_replica_group, vocab_size, eps, logits,
                    sample=None):
    """hidden_states [T, H] -> tokens. This rank's logits go to ``logits`` [T, V_s] fp32 shared HBM, each program writing
    its half of the columns. ``sample``: see gumbel_scores; None: greedy."""
    T, H = hidden_states.shape
    v_s = lm_head_weight_t.shape[1]
    T_._validate_mtp_greedy_tail(hidden_states, gamma, lm_head_weight_t, vocab_base, vocab_size, T, H, v_s)
    xt, rms = T_._norm_stage(hidden_states, eps, T, H)
    xt_chunks = T_._transpose_activations(xt, T_._load_gamma_broadcast(gamma, H, T), T, H)
    cols = v_s // 2  # each LNC2 program computes its half of the shard's columns
    col0 = nl.program_id(0) * cols
    logits_sb = nl.ndarray((P_MAX, cols), dtype=nl.float32, buffer=nl.sbuf)
    for v_tile in TiledRange(cols, F_MAX):
        v0, v_len = v_tile.start_offset, v_tile.size
        acc_ps = nl.ndarray((P_MAX, F_MAX), dtype=nl.float32, buffer=nl.psum)
        for c in range(div_ceil(H, P_MAX)):
            h0 = c * P_MAX
            h_len = min(P_MAX, H - h0)
            w_sb = nl.ndarray((P_MAX, F_MAX), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=w_sb[0:h_len, 0:v_len], src=lm_head_weight_t[h0:h0 + h_len, col0 + v0:col0 + v0 + v_len],
                          dge_mode=nisa.dge_mode.none)
            nisa.nc_matmul(dst=acc_ps[0:T, 0:v_len], stationary=xt_chunks[c][0:h_len, 0:T],
                           moving=w_sb[0:h_len, 0:v_len], accumulate=c > 0)
        nisa.tensor_scalar(dst=logits_sb[0:T, v0:v0 + v_len], data=acc_ps[0:T, 0:v_len], op0=nl.multiply,
                           operand0=rms[0:T, 0:1])
    nisa.dma_copy(dst=logits[0:T, col0:col0 + cols], src=logits_sb[0:T, 0:cols])
    score_sb = gumbel_scores(logits_sb, T, cols, col0, sample) if sample is not None else logits_sb
    local_max, local_idx = T_._local_argmax(score_sb, vocab_base, T, cols, col0)
    return T_._global_argmax_lnc2(local_max, local_idx, vocab_replica_group, vocab_size, T)

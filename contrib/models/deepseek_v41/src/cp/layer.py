# SPDX-License-Identifier: Apache-2.0
"""The two sublayers of a DeepSeek-V4.1 layer over a rank's residual rows, for the encoder and the decoder tail.

Traced code: ``k`` holds the kernels (pf/kernels), ``comm`` the collectives, ``st`` a step's inputs (inputs.py)."""

from __future__ import annotations

import torch

SCALE = 512**-0.5  # of the attention scores


class Comm:
    """All-gathers and reduce-scatters over the chip's four ranks (tp) and over all 64 (world)."""

    def __init__(self, tp, world):
        self.tp_group, self.world_group = tp, world

    @staticmethod
    def _gather(group, x, dim):
        import torch.distributed._functional_collectives as funcol

        return funcol.all_gather_tensor(x.movedim(dim, 0).contiguous(), 0, group).movedim(0, dim)

    @staticmethod
    def _scatter(group, x):
        import torch.distributed._functional_collectives as funcol

        return funcol.reduce_scatter_tensor(x.contiguous(), "sum", 0, group)

    def tp_gather(self, x, dim: int = 0):
        return self._gather(self.tp_group, x, dim)

    def tp_scatter(self, x):
        return self._scatter(self.tp_group, x)

    def world_gather(self, x):
        return self._gather(self.world_group, x, 0)

    def world_scatter(self, x):
        return self._scatter(self.world_group, x)


def front(k, W, sublayer: str, h, mix):
    """The sublayer's normalized input [R, 5120] and its hyper-connection weights: (x, next mix, post, comb)."""
    norm = W["attn_norm" if sublayer == "attn" else "ffn_norm"]
    return k.hc_front(h, mix, W[f"hc_{sublayer}_fn"], W[f"hc_{sublayer}_scale"], W[f"hc_{sublayer}_base"], norm)


def queries(k, comm, W, qr, rows):
    """All 64 heads of this rank's rows [R, 64, 512]: a rank computes its 16 heads for the rows of its CP index."""
    q = k.linear(comm.tp_gather(qr), W["wq_b_q"], W["wq_b_s"]).unflatten(-1, (-1, 512))  # [Q, 16, 512]
    q = comm.tp_gather(q.unsqueeze(0))  # [4, Q, 16, 512]
    q = q.narrow(1, rows, qr.shape[0]) if isinstance(rows, int) else q.index_select(1, rows)
    return q.permute(1, 0, 2, 3).reshape(qr.shape[0], -1, 512)


def outputs(k, comm, W, o, heads):
    """The attention's output [R, 5120] from all heads of this rank's rows: a rank projects its 16 heads."""
    o = comm.tp_gather(o)  # [Q, 64, 512]
    o = o.narrow(1, heads, 16) if isinstance(heads, int) else o.index_select(1, heads)
    y = k.o_path(o.reshape(o.shape[0], -1), W["wo_a_q"], W["wo_a_s"], W["wo_b_q"], W["wo_b_s"])
    return comm.tp_scatter(y.float()).to(torch.bfloat16)


def ffn(k, comm, W, cfg, h, mix, st):
    """The routed experts and the shared one -> (h, next mix). ``st["last_rows"]``: only these rows' outputs count."""
    x, mix, post, comb = front(k, W, "ffn", h, mix)
    weights, experts = k.route(x, W["gate_w"], W["gate_b"], cfg["route_scale"])
    weights = weights * st["real"][:, None]
    x_all = comm.world_gather(k.act_quant(x))
    weights = comm.world_gather(weights)
    experts = comm.world_gather(experts.to(torch.int32))
    # An edge from the last gather to the experts' block lists (the added value is always 0): without it the lists were
    # built before the gather and held device memory through it
    zero = torch.gt(x_all[:1, :1].float(), float("inf")).to(weights.dtype)
    if "last_rows" in st:
        local = experts.long() - st["expert0"]
        affinity = torch.stack([(weights * (local == e)).sum(-1) for e in range(W["moe_gu"].shape[0])], 1) + zero
        y = k.experts_of_rows(x_all, affinity, st["last_rows"], W["moe_gu"], W["moe_dn"])
    else:
        y = k.experts(x_all, weights + zero, experts, st["expert0"], W["moe_gu"], W["moe_dn"])
    cp_rows = st["cp_row0"] + torch.arange(4 * x.shape[0], device=x.device)
    shared = k.shared_mlp(x_all.index_select(0, cp_rows), W, cfg["swiglu_limit"])
    out = comm.world_scatter(y.float()) + comm.tp_scatter(shared.float())
    return k.hc_post(out.to(torch.bfloat16), h, post, comb), mix

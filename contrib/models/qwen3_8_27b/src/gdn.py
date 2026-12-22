# SPDX-License-Identifier: Apache-2.0
"""Gated-delta-net linear attention of Qwen3.8 with a paged recurrent state.

>>> PARALLELISM: TP <<<
- Rank r owns the key heads [r*nk, (r+1)*nk) and the value heads that read
  them (GQA 3). in_proj_qkv and conv1d are sharded block by block (q, k, v), then
  blocked by physical core (see ``__init__``);
  z, a, b, A_log and dt_bias by value head. out_proj is row-parallel with an
  all-reduce.

State (one page per request and layer in the recurrent cache of Model Runner
V2, bound by ``bind_kv_cache``):
- conv: ``[conv_dim_per_rank, K - 1]`` in bf16, the last K - 1 conv inputs.
- ssm: ``[Dk, Hv_per_rank, Dv]`` (fp32 by default), the delta-rule state.
Each step reads ``recurrent_state_read_page_ids`` (zeros for a cold request)
and writes ``recurrent_state_write_page_ids``. Page 0 is the null page.

Prefix caching (``mamba_cache_mode="align"``): a prefill step that carries
``recurrent_state_prefill_checkpoint_offsets`` has two write columns; column 0
gets the state after ``offset`` tokens of the chunk (a multiple of the gdn_cte
chunk), column 1 the final state.

Kernels: ``NF.qkv_proj`` for the input projections, ``gdn_conv1d`` and
``gdn_prefill`` (gdn_cte) for prefill, the fused decode kernel
(``kernels/gdn_decode.py``) for decode, ``NF.o_proj`` for out_proj. Each has a
torch path (CPU).
"""

import torch
import torch.nn.functional as F
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from vllm_neuron.functional import gated_delta_net as gdn
from vllm_neuron.functional.recurrent_state import (
    read_mamba_state_pages,
    write_mamba_state_pages,
)
from .kernel_gate import kernel_ok, torch_forced
from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader, set_weight_loader

from .config import Qwen38Config, gdn_state_layout
from .layers import gated_rms_norm, stable_softplus

PROJ_COLUMN_ALIGN = 128


def _aligned(width: int) -> int:
    return -(-width // PROJ_COLUMN_ALIGN) * PROJ_COLUMN_ALIGN


def _pad_rows(tensor: torch.Tensor, rows: int) -> torch.Tensor:
    pad = rows - tensor.shape[0]
    if pad == 0:
        return tensor
    zeros = torch.zeros(pad, *tensor.shape[1:], dtype=tensor.dtype)
    return torch.cat([tensor, zeros], dim=0)


def _project(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if kernel_ok("gdn_proj", x):
        return NF.qkv_proj(hidden=x.unsqueeze(0), qkv_weights=weight).squeeze(0)
    return x @ weight


class Qwen38GatedDeltaNet(nn.Module):
    def __init__(self, config: Qwen38Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.linear_attn"
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.eps = config.rms_norm_eps

        self.tp_group = get_tp_group()
        self.world_size = tp = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        if config.linear_num_key_heads % tp:
            raise ValueError(f"linear_num_key_heads is not divisible by TP {tp}.")

        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.conv_kernel = config.linear_conv_kernel_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim

        self.nk = self.num_k_heads // tp
        self.nv = self.num_v_heads // tp
        self.key_dim_per_rank = self.nk * self.head_k_dim
        self.value_dim_per_rank = self.nv * self.head_v_dim
        self.conv_dim_per_rank = 2 * self.key_dim_per_rank + self.value_dim_per_rank
        self.state_shapes, self.state_dtypes = gdn_state_layout(config, tp)

        h = self.hidden_size
        # The input projection and the conv channels are blocked by physical
        # core (LNC 2): block c holds q | k | v | z | b | a of key heads
        # [c * nk / 2, (c + 1) * nk / 2) and their value heads, so each core of
        # the fused decode kernel reads one contiguous run per weight row. The
        # conv state uses the same channel order. Prefill projects each block
        # with its own kernel call (<= 4096 columns).
        self.blocks = 2 if self.nk % 2 == 0 else 1
        nkb, nvb = self.nk // self.blocks, self.nv // self.blocks
        self.qk_block = nkb * self.head_k_dim
        self.v_block = nvb * self.head_v_dim
        self.nv_block = nvb
        self.conv_block = 2 * self.qk_block + self.v_block
        self.block_used = self.conv_block + self.v_block + 2 * nvb
        self.block_width = _aligned(self.block_used)
        self.in_proj_weight = nn.Parameter(
            torch.empty(self.blocks, h, self.block_width, dtype=self.dtype)
        )
        self.conv1d_weight = nn.Parameter(
            torch.empty(self.conv_dim_per_rank, self.conv_kernel, dtype=self.dtype)
        )
        self.A_log = nn.Parameter(torch.empty(self.nv, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(self.nv, dtype=torch.float32))
        self.norm_weight = nn.Parameter(torch.empty(self.head_v_dim, dtype=self.dtype))
        self.out_proj_weight = nn.Parameter(
            torch.empty(self.value_dim_per_rank, h, dtype=self.dtype)
        )

        self.state_cache_bases: tuple[torch.Tensor, ...] = ()
        self.state_cache_layout = None
        # Set by the model after bind_kv_cache when the fused decode kernel runs.
        self.decode_kernel = None

        self.register_buffer("gdn_mask_pack", gdn.build_gdn_mask_pack(), persistent=False)
        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        kd, vd, nv = self.key_dim_per_rank, self.value_dim_per_rank, self.nv
        key_dim = self.key_dim
        blocks, kb, vb, nvb = self.blocks, self.qk_block, self.v_block, self.nv_block

        def conv_rows(tensor, rank):
            """The rank's conv channels [*, ...] in the core-blocked order."""
            q = tensor[rank * kd : (rank + 1) * kd]
            k = tensor[key_dim + rank * kd : key_dim + (rank + 1) * kd]
            v = tensor[2 * key_dim + rank * vd : 2 * key_dim + (rank + 1) * vd]
            parts = []
            for c in range(blocks):
                parts += [q[c * kb : (c + 1) * kb], k[c * kb : (c + 1) * kb], v[c * vb : (c + 1) * vb]]
            return torch.cat(parts, dim=0)

        def in_proj_transform(slices, rank):
            qkv, z, b, a = slices
            conv = conv_rows(qkv, rank)
            z = z[rank * vd : (rank + 1) * vd]
            b = b[rank * nv : (rank + 1) * nv]
            a = a[rank * nv : (rank + 1) * nv]
            cb = self.conv_block
            out = []
            for c in range(blocks):
                rows = torch.cat(
                    [
                        conv[c * cb : (c + 1) * cb],
                        z[c * vb : (c + 1) * vb],
                        b[c * nvb : (c + 1) * nvb],
                        a[c * nvb : (c + 1) * nvb],
                    ],
                    dim=0,
                )
                out.append(_pad_rows(rows, self.block_width).T)
            return torch.stack(out, dim=0).contiguous()

        def conv_transform(slices, rank):
            return conv_rows(slices[0], rank).reshape(kd * 2 + vd, -1)

        def head_transform(slices, rank):
            return slices[0][rank * nv : (rank + 1) * nv]

        def out_transform(slices, rank):
            return slices[0][:, rank * vd : (rank + 1) * vd].T.contiguous()

        set_weight_loader(self.in_proj_weight, SafetensorsWeightLoader(transform=in_proj_transform))
        set_weight_loader(self.conv1d_weight, SafetensorsWeightLoader(transform=conv_transform))
        for param in (self.A_log, self.dt_bias):
            set_weight_loader(param, SafetensorsWeightLoader(transform=head_transform))
        set_weight_loader(self.out_proj_weight, SafetensorsWeightLoader(transform=out_transform))

    # -- Shared math ----------------------------------------------------------

    def _project_in(self, x: torch.Tensor):
        """``mixed`` [T, C] in the core-blocked conv order, and z, b, a in head order."""
        x = x.to(self.dtype)
        cb, vb, nvb = self.conv_block, self.v_block, self.nv_block
        mixed, z, b, a = [], [], [], []
        for c in range(self.blocks):
            proj = _project(x, self.in_proj_weight[c])
            mixed.append(proj[:, :cb])
            z.append(proj[:, cb : cb + vb])
            b.append(proj[:, cb + vb : cb + vb + nvb])
            a.append(proj[:, cb + vb + nvb : cb + vb + 2 * nvb])
        return tuple(torch.cat(t, dim=-1).contiguous() for t in (mixed, z, b, a))

    def _torch_conv(self, window: torch.Tensor) -> torch.Tensor:
        out = F.conv1d(
            window.to(torch.float32),
            self.conv1d_weight.to(torch.float32).unsqueeze(1),
            groups=self.conv_dim_per_rank,
        )
        return F.silu(out).to(self.dtype)

    def _conv(self, mixed: torch.Tensor, prev_conv: torch.Tensor) -> torch.Tensor:
        """Causal conv + SiLU of ``mixed`` [R, C, S] after ``prev_conv`` [R, C, K-1]."""
        prev_conv = prev_conv.to(self.dtype)
        if not torch_forced("gdn_conv") and gdn.gdn_conv1d_reject_reason(mixed, prev_conv, self.conv_kernel) is None:
            return gdn.gdn_conv1d(mixed, self.conv1d_weight, prev_conv)
        return self._torch_conv(torch.cat([prev_conv, mixed], dim=-1))

    def _conv_tail(self, prev_conv, mixed, num_valid):
        """The last K - 1 inputs before token ``num_valid`` of each row, by one-hot matmuls."""
        history = self.conv_kernel - 1
        device = mixed.device
        out_col = torch.arange(history, device=device).reshape(1, 1, -1)
        target = num_valid.reshape(-1, 1, 1).to(torch.long) + out_col
        prev_col = torch.arange(history, device=device).reshape(1, -1, 1)
        new_col = torch.arange(mixed.shape[-1], device=device).reshape(1, -1, 1) + history
        from_prev = (prev_col == target).to(self.dtype)
        from_new = (new_col == target).to(self.dtype)
        return torch.bmm(prev_conv.to(self.dtype), from_prev) + torch.bmm(mixed, from_new)

    def _split_heads(self, conv_out: torch.Tensor):
        lead = conv_out.shape[:-1]
        kb = self.qk_block
        blocked = conv_out.reshape(*lead, self.blocks, self.conv_block)
        q = blocked[..., :kb].reshape(*lead, self.nk, self.head_k_dim)
        k = blocked[..., kb : 2 * kb].reshape(*lead, self.nk, self.head_k_dim)
        v = blocked[..., 2 * kb :].reshape(*lead, self.nv, self.head_v_dim)
        return q, k, v

    def _gates(self, b: torch.Tensor, a: torch.Tensor, valid: torch.Tensor):
        """fp32 log decay ``g`` and update gate ``beta``; a pad token gets 0 and 0."""
        beta = torch.sigmoid(b.float())
        g = -self.A_log.float().exp() * stable_softplus(a.float() + self.dt_bias.float())
        mask = valid.to(torch.float32).unsqueeze(-1)
        return g * mask, beta * mask

    def _norm(self, core: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        tokens = z.shape[0]
        core = core.to(self.dtype).reshape(tokens * self.nv, self.head_v_dim)
        z = z.reshape(tokens * self.nv, self.head_v_dim)
        out = gated_rms_norm(core, z, self.norm_weight, self.eps)
        return out.reshape(tokens, self.value_dim_per_rank)

    def _out_proj(self, out: torch.Tensor) -> torch.Tensor:
        out = out.to(self.dtype)
        if kernel_ok("gdn_oproj", out):
            output = NF.o_proj(out.unsqueeze(0), self.out_proj_weight).squeeze(0)
        else:
            output = out @ self.out_proj_weight
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)
        return output

    # -- Recurrent state ------------------------------------------------------

    def _read_state(self, meta):
        conv, ssm = read_mamba_state_pages(
            self.state_cache_bases,
            self.state_cache_layout,
            meta["recurrent_state_read_page_ids"].to(torch.int32),
            cold=meta["recurrent_state_cold"],
        )
        # The ssm state is stored [Dk, Hv, Dv] (one run per key row for the
        # fused decode kernel); the math uses [Hv, Dk, Dv]. A 16-bit stored state
        # (QWEN38_SSM_STATE_DTYPE) is widened: the recurrence runs in fp32.
        return conv, ssm.transpose(-3, -2).to(torch.float32)

    def _store_ssm(self, ssm):
        dt = self.state_dtypes[1]
        if dt == torch.float16:  # saturate instead of inf (fp16 max 65504)
            ssm = ssm.float().clamp(-65504.0, 65504.0)
        return ssm.to(dt)

    def _write_state(self, meta, conv, ssm) -> None:
        write_mamba_state_pages(
            self.state_cache_bases,
            self.state_cache_layout,
            meta["recurrent_state_write_page_ids"].to(torch.int32),
            (conv.to(self.state_dtypes[0]), self._store_ssm(ssm).transpose(-3, -2).contiguous()),
        )

    # -- Forward --------------------------------------------------------------

    def forward(self, hidden_states, attn_metadata, valid, is_prefill):
        if not self.state_cache_bases:
            raise RuntimeError(f"The recurrent state of {self.layer_name} is not bound.")
        meta = attn_metadata[self.layer_name]
        if is_prefill:
            return self._forward_prefill(hidden_states, meta, valid)
        if self.decode_kernel is not None:
            out = self.decode_kernel(self, hidden_states, meta, valid)
            if out is not None:
                return self._out_proj(out)
        return self._forward_decode(hidden_states, meta, valid)

    def _forward_prefill(self, hidden_states, meta, valid):
        rows = meta["recurrent_state_read_page_ids"].shape[0]
        tokens = hidden_states.shape[0]
        if tokens % rows:
            raise ValueError(f"The prefill step has {tokens} tokens for {rows} requests.")
        seq = tokens // rows
        mixed_qkv, z, b, a = self._project_in(hidden_states)
        mixed_qkv = torch.where(valid.unsqueeze(-1), mixed_qkv, torch.zeros_like(mixed_qkv))
        mixed = mixed_qkv.reshape(rows, seq, -1).transpose(1, 2).contiguous()  # [R, C, S]

        prev_conv, prev_ssm = self._read_state(meta)
        conv_out = self._conv(mixed, prev_conv).transpose(1, 2)  # [R, S, C]
        q, k, v = self._split_heads(conv_out)
        g, beta = self._gates(b, a, valid)
        g = g.reshape(rows, seq, self.nv)
        beta = beta.reshape(rows, seq, self.nv)

        offsets = meta.get("recurrent_state_prefill_checkpoint_offsets")
        num_valid = valid.reshape(rows, seq).to(torch.long).sum(dim=1)
        q, k, v = q.to(self.dtype), k.to(self.dtype), v.to(self.dtype)
        if not torch_forced("gdn_cte") and gdn.gdn_prefill_reject_reason(q, v) is None:
            # gdn_cte normalizes q and k and maps the value heads to the key heads.
            core, new_ssm = gdn.gdn_prefill(
                q, k, v, g, beta, prev_ssm, self.gdn_mask_pack, checkpoint_offsets=offsets
            )
        else:
            qr, kr = gdn.repeat_gdn_key_heads(q, k, self.nv)
            core, states = gdn.recurrent_gated_delta_rule(
                qr, kr, v, g, beta, initial_state=prev_ssm,
                return_state_checkpoints=offsets is not None,
            )
            if offsets is None:
                new_ssm = states
            else:
                # states: [R, S, Hv, Dk, Dv], the state after each token.
                def state_after(count):
                    idx = (count.to(torch.long) - 1).clamp(min=0)
                    picked = states[torch.arange(rows), idx]
                    return torch.where(
                        (count > 0).view(-1, 1, 1, 1), picked, prev_ssm.to(picked.dtype)
                    )

                ckpt = torch.minimum(offsets.reshape(-1).to(torch.long), num_valid)
                new_ssm = torch.stack((state_after(ckpt), state_after(num_valid)), dim=1)
        new_conv = self._conv_tail(prev_conv, mixed, num_valid)
        if offsets is not None:
            ckpt = torch.minimum(offsets.reshape(-1).to(torch.long), num_valid)
            ckpt_conv = self._conv_tail(prev_conv, mixed, ckpt)
            new_conv = torch.stack((ckpt_conv, new_conv), dim=1)
        self._write_state(meta, new_conv, new_ssm)
        core = core.reshape(tokens, self.nv, self.head_v_dim)
        return self._out_proj(self._norm(core, z))

    def _forward_decode(self, hidden_states, meta, valid):
        rows = hidden_states.shape[0]
        mixed_qkv, z, b, a = self._project_in(hidden_states)
        prev_conv, prev_ssm = self._read_state(meta)
        prev_conv = prev_conv.to(self.dtype)
        mixed = mixed_qkv.unsqueeze(-1)  # [R, C, 1]
        window = torch.cat([prev_conv, mixed], dim=-1)
        conv_out = self._torch_conv(window)[..., 0]  # [R, C]
        new_conv = window[..., 1:]
        q, k, v = self._split_heads(conv_out.unsqueeze(1))  # [R, 1, heads, D]
        g, beta = self._gates(b, a, valid)
        qr, kr = gdn.repeat_gdn_key_heads(q, k, self.nv)
        core, new_ssm = gdn.recurrent_gated_delta_rule(
            qr, kr, v, g.unsqueeze(1), beta.unsqueeze(1), initial_state=prev_ssm
        )
        out = self._norm(core.reshape(rows, self.nv, self.head_v_dim), z)
        keep = valid.reshape(-1, 1, 1)
        new_conv = torch.where(keep, new_conv, prev_conv)
        new_ssm = torch.where(keep.unsqueeze(-1), new_ssm.to(prev_ssm.dtype), prev_ssm)
        self._write_state(meta, new_conv, new_ssm)
        return self._out_proj(out)

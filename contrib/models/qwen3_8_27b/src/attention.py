# SPDX-License-Identifier: Apache-2.0
"""Gated full attention of Qwen3.8 (head_dim 256).

- Partial RoPE on the first 64 of 256 dims, per-head q/k RMSNorm with the
  (1 + w) scale, and a sigmoid output gate: ``o_proj(attn * sigmoid(gate))``.
- The loader reorders the q and k dims of each head into the kernel order of
  ``rope_head_ranges``, so that the half-split RoPE of the kernels gives the
  partial RoPE of the checkpoint. The K cache holds K in that order.

Kernels:
- Decode (default, ``QWEN38_KT_LAYOUT=1``): ``NF.qkv_proj`` with the fused q/k
  norm and RoPE, the cache write, and ``kernels/attn_decode.py`` over the paged
  cache. The K cache then holds each 512-token half-block transposed
  (``[d, 512]``, see ``K_SUB``), which that kernel and the prefill kernel
  (``k_pre_transposed``) read without transposes.
- Decode with ``QWEN38_KT_LAYOUT=0``: ``NF.attention_decode``
  (attention_block_tkg) does the qkv projection, the q/k norm, the RoPE and the
  attention over the paged cache (natural K layout). ``W_out`` is None because
  the gate comes before o_proj, and ``update_cache`` is False.
- Prefill: ``NF.qkv_proj`` with the fused q/k norm and RoPE, a cache write,
  and the nkilib ``attention_segmented_cte`` kernel over the paged cache. The
  vLLM Neuron wrapper of that kernel gates head_dim at 128; the nkilib kernel
  takes up to 512, so this module calls it directly.
- The PyTorch path runs when a kernel cannot run (CPU).

>>> PARALLELISM: TP <<< Q heads are sharded, one KV head per rank at TP 4
(replicated when TP > 4). o_proj is row-parallel with an all-reduce.
"""

import os

import torch
from nkilib.core.utils.common_types import NormType
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from vllm_neuron.functional.attention import attention_segmented_cte as seg_cte
from vllm_neuron.functional.attention.attention_decode import (
    _can_use_attention_block_kernel,
)
from vllm_neuron.model.kv_cache import paged_slot_indices
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from .kernel_gate import kernel_ok, torch_forced

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader, set_weight_loader

from .config import Qwen38Config
from .kernels import attn_decode as decode_kernel
from .kernels import kv_write as kv_write_kernel
from .kernels import seg_cte_kt
from .layers import OffsetRMSNorm, apply_half_rope, rope_permutation

MASK_VALUE = -30000.0
# The nkilib attention_segmented_cte head-dim limit for any segment size.
SEGMENTED_MAX_HEAD_DIM = 256
# nkilib attention_segmented_cte loads a K block onto partitions (block <= 128) or,
# on its fast path, 16 blocks at a time; larger blocks are split (see _kernel_block_view).
SEGMENTED_KERNEL_BLOCK = 128
# Tokens per transposed K sub-block of the K^T cache layout.
K_SUB = 512
KT_LAYOUT_ENV = "QWEN38_KT_LAYOUT"
FP8_MAX = 240.0  # trn2 runs float8_e4m3fn as the legacy e4m3 (UNSAFE_FP8FNCAST): max 240


def project_in(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """x [T, H] @ weight [H, N] with the qkv_proj kernel (no norm)."""
    return NF.qkv_proj(hidden=x.unsqueeze(0), qkv_weights=weight)[0]


def project_out(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """x [T, ND] @ weight [ND, H] with the o_proj kernel."""
    return NF.o_proj(x.unsqueeze(0), weight)[0]


class Qwen38Attention(nn.Module):
    def __init__(self, config: Qwen38Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.dtype = config.torch_dtype
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.rotary_dim = config.rotary_dim
        self.scaling = config.head_dim**-0.5
        self.eps = config.rms_norm_eps

        self.tp_group = get_tp_group()
        self.world_size = tp = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        nkv = config.num_key_value_heads
        if config.num_attention_heads % tp:
            raise ValueError(f"num_attention_heads is not divisible by TP {tp}.")
        if tp > nkv and tp % nkv:
            raise ValueError(f"TP {tp} is not a multiple of the {nkv} KV heads.")
        self.heads_per_rank = config.num_attention_heads // tp
        if tp <= nkv:
            self.kv_heads_per_rank = nkv // tp
            self.kv_head_start = self.rank * self.kv_heads_per_rank
        else:
            self.kv_heads_per_rank = 1
            self.kv_head_start = self.rank // (tp // nkv)
        self.groups = self.heads_per_rank // self.kv_heads_per_rank

        h, d = self.hidden_size, self.head_dim
        self.q_size = self.heads_per_rank * d
        self.kv_size = self.kv_heads_per_rank * d
        # Columns: [query of each local head | K | V], q/k dims in kernel order.
        self.qkv_proj_weight = nn.Parameter(
            torch.empty(h, self.q_size + 2 * self.kv_size, dtype=self.dtype)
        )
        self.gate_proj_weight = nn.Parameter(torch.empty(h, self.q_size, dtype=self.dtype))
        self.o_proj_weight = nn.Parameter(torch.empty(self.q_size, h, dtype=self.dtype))
        self.q_norm = OffsetRMSNorm(d, config.rms_norm_eps, self.dtype)
        self.k_norm = OffsetRMSNorm(d, config.rms_norm_eps, self.dtype)

        self.k_cache = None
        self.v_cache = None
        # K^T cache layout (see K_SUB): one KV head per rank and a block size that is a
        # multiple of K_SUB (decided in bind_cache).
        self._kt_wanted = os.environ.get(KT_LAYOUT_ENV, "1") == "1" and self.kv_heads_per_rank == 1
        self.k_transposed = False
        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        d, hpr = self.head_dim, self.heads_per_rank
        kv0, kvpr = self.kv_head_start, self.kv_heads_per_rank
        perm = rope_permutation(self.rotary_dim, d)
        q_size = self.q_size

        def qkv_transform(slices, rank):
            q_proj, k_proj, v_proj = slices
            parts = []
            for g in range(rank * hpr, (rank + 1) * hpr):
                parts.append(q_proj[g * 2 * d : g * 2 * d + d, :][perm])
            for kh in range(kv0, kv0 + kvpr):
                parts.append(k_proj[kh * d : (kh + 1) * d, :][perm])
            parts.append(v_proj[kv0 * d : (kv0 + kvpr) * d, :])
            return torch.cat(parts, dim=0).T.contiguous()

        def gate_transform(slices, rank):
            q_proj = slices[0]
            parts = [
                q_proj[g * 2 * d + d : (g + 1) * 2 * d, :]
                for g in range(rank * hpr, (rank + 1) * hpr)
            ]
            return torch.cat(parts, dim=0).T.contiguous()

        def o_transform(slices, rank):
            o = slices[0][:, rank * q_size : (rank + 1) * q_size]
            return o.T.contiguous()

        def norm_transform(slices, rank):
            return slices[0][:][perm]

        set_weight_loader(self.qkv_proj_weight, SafetensorsWeightLoader(transform=qkv_transform))
        set_weight_loader(self.gate_proj_weight, SafetensorsWeightLoader(transform=gate_transform))
        set_weight_loader(self.o_proj_weight, SafetensorsWeightLoader(transform=o_transform))
        for norm in (self.q_norm, self.k_norm):
            set_weight_loader(norm.weight, SafetensorsWeightLoader(transform=norm_transform))

    # -- Shared pieces -------------------------------------------------------

    def _qk_gammas(self):
        """The [1, d] q and k norm scales (1 + w) for the kernels."""
        w_q = (1.0 + self.q_norm.weight.float()).to(self.dtype).view(1, -1)
        w_k = (1.0 + self.k_norm.weight.float()).to(self.dtype).view(1, -1)
        return w_q, w_k

    def _project(self, x, cos, sin):
        """Return q, k, v [T, heads, d]. q and k have the norm and the RoPE."""
        t = x.shape[0]
        if kernel_ok("attn_proj", x):
            w_q, w_k = self._qk_gammas()
            qkv = NF.qkv_proj(
                hidden=x.unsqueeze(0),
                qkv_weights=self.qkv_proj_weight,
                bias=None,
                d_head=self.head_dim,
                cos_cache=cos.unsqueeze(0),
                sin_cache=sin.unsqueeze(0),
                num_q_heads=self.heads_per_rank,
                num_kv_heads=self.kv_heads_per_rank,
                qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
                qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
                qk_norm_pre_rope_eps=self.eps,
                qk_norm_pre_rope_q_gamma=w_q,
                qk_norm_pre_rope_k_gamma=w_k,
            )[0]
            q, k, v = torch.split(qkv, [self.q_size, self.kv_size, self.kv_size], -1)
            q = q.reshape(t, self.heads_per_rank, self.head_dim)
            k = k.reshape(t, self.kv_heads_per_rank, self.head_dim)
            v = v.reshape(t, self.kv_heads_per_rank, self.head_dim)
            return q, k, v
        qkv = x @ self.qkv_proj_weight
        q, k, v = torch.split(qkv, [self.q_size, self.kv_size, self.kv_size], -1)
        q = self.q_norm(q.reshape(t, self.heads_per_rank, self.head_dim))
        k = self.k_norm(k.reshape(t, self.kv_heads_per_rank, self.head_dim))
        v = v.reshape(t, self.kv_heads_per_rank, self.head_dim)
        return apply_half_rope(q, cos, sin), apply_half_rope(k, cos, sin), v

    def _write_cache(self, k, v, slot_mapping, block_size):
        """Write K, V [T, KVH, D] at ``slot_mapping`` (a pad slot goes to block 0)."""
        blocks, offs = paged_slot_indices(
            slot_mapping.to(torch.int64), block_size, self._kshape[0]
        )
        n = blocks.shape[0]
        heads = torch.arange(
            self.kv_heads_per_rank, dtype=torch.int64, device=k.device
        ).repeat_interleave(n)
        blocks = blocks.repeat(self.kv_heads_per_rank)
        offs = offs.repeat(self.kv_heads_per_rank)
        k_flat = self._to_cache(k.transpose(0, 1).reshape(-1, self.head_dim))
        v_flat = self._to_cache(v.transpose(0, 1).reshape(-1, self.head_dim))
        if self.k_transposed and self._kv_carrier is not None:
            return self._write_cache_kernel(k_flat, v_flat, blocks, offs, block_size, slot_mapping >= 0)
        self.v_cache.index_put_((blocks, heads, offs), v_flat.to(self.v_cache.dtype))
        if not self.k_transposed:
            self.k_cache.index_put_((blocks, heads, offs), k_flat.to(self.k_cache.dtype))
            return self.k_cache, self.v_cache
        # K^T layout: token `off` of block `b` is column off % K_SUB of the [d, K_SUB]
        # sub-block b * (block_size // K_SUB) + off // K_SUB.
        self._check_kt_block(block_size)
        d = self.head_dim
        sub = blocks * (block_size // K_SUB) + offs // K_SUB
        base = sub * (d * K_SUB) + offs % K_SUB
        idx = base.unsqueeze(1) + torch.arange(d, dtype=torch.int64, device=k.device).unsqueeze(0) * K_SUB
        self.k_cache.view(-1).index_put_((idx.reshape(-1),), k_flat.reshape(-1).to(self.k_cache.dtype))
        return self.k_cache, self.v_cache

    def _write_cache_kernel(self, k_flat, v_flat, blocks, offs, block_size, valid):
        """K^T + V cache write with the NKI kernel (one DMA per token and cache, instead
        of a byte-granular index_put_). Returns the K/V cache views to read afterwards
        (views of the kernel's aliased output, so the reads follow the write)."""
        self._check_kt_block(block_size)
        d = self.head_dim
        sub = blocks * (block_size // K_SUB) + offs // K_SUB
        k_base = (sub * (d * K_SUB) + offs % K_SUB).to(torch.int32).view(1, -1).contiguous()
        v_base = ((blocks * block_size + offs) * d).to(torch.int32).view(1, -1).contiguous()
        kq = k_flat.to(self._kdtype).contiguous()
        vq = v_flat.to(self._vdtype).contiguous()
        kc, vc = kv_write_kernel.kv_write(self.k_cache, self.v_cache, kq, vq, k_base, v_base, valid.reshape(-1))
        return kc, vc

    def _to_cache(self, x):
        """Cast to the cache dtype. FP8 (e4m3, scale 1): clamp to its range, so an
        outlier saturates instead of becoming NaN. K is RMS-normed; V of this model
        stays far inside the range."""
        if self._kdtype == torch.float8_e4m3fn:
            return x.float().clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        return x.to(self._kdtype)

    def bind_cache(self, k_cache, v_cache):
        """Bind the [blocks, kv_heads, block, d] caches and pick the K layout."""
        self.k_cache, self.v_cache = k_cache, v_cache
        # Python metadata of the caches: with the NKI write the forward must not touch the
        # cache views at all (a view input aliasing the mutated carrier makes the compiler
        # copy the whole carrier, ~1.8 GB per layer).
        self._kshape, self._kdtype = tuple(k_cache.shape), k_cache.dtype
        self._vshape, self._vdtype = tuple(v_cache.shape), v_cache.dtype
        self.k_transposed = self._kt_wanted and k_cache.shape[2] % K_SUB == 0
        self._kv_carrier, self._v_off = None, 0
        if self.k_transposed:
            decode_kernel.prepare()  # build the kernel shims outside the traced forward
            seg_cte_kt.qwen38_shim()
            self._bind_kv_carrier(k_cache, v_cache)

    def _bind_kv_carrier(self, k_cache, v_cache):
        """Find the raw storage carrier of the K^T cache for the NKI cache write
        (``QWEN38_KV_WRITE=0`` keeps the torch ``index_put_`` write)."""
        if os.environ.get("QWEN38_KV_WRITE", "1") == "0" or self.kv_heads_per_rank != 1:
            return
        base = k_cache
        while base._base is not None:
            base = base._base
        es = k_cache.element_size()
        if (base.element_size() != es or es != 1 or not base.is_contiguous()
                or base.data_ptr() != k_cache.data_ptr() or not k_cache.is_contiguous()
                or not v_cache.is_contiguous() or v_cache.untyped_storage().data_ptr() != base.untyped_storage().data_ptr()):
            return
        v_off = (v_cache.data_ptr() - base.data_ptr()) // es
        if v_off + v_cache.numel() > base.numel() or base.numel() >= 2**31:
            return
        kv_write_kernel.prepare()
        # The kernel takes k_cache / v_cache themselves (graph inputs: the forward adapter
        # touches them) as in-place outputs; readers use those outputs whole.
        self._kv_carrier, self._v_off = base, v_off

    def _check_kt_block(self, block_size):
        if block_size % K_SUB:
            raise ValueError(
                f"The K^T cache layout needs a block size that is a multiple of {K_SUB}, got "
                f"{block_size}. Set {KT_LAYOUT_ENV}=0."
            )

    def _k_natural(self, k):
        """Blocks of the K cache ``[..., 1, block, d]`` in natural order from the K^T layout."""
        if not self.k_transposed:
            return k
        *lead, heads, bs, d = k.shape
        kt = k.reshape(*lead, heads, bs // K_SUB, d, K_SUB)
        return kt.transpose(-1, -2).reshape(*lead, heads, bs, d)

    def _gather_cache(self, block_table, k_live=None, v_live=None):
        bt = block_table.to(torch.int64)
        bt = torch.where(bt < 0, torch.zeros_like(bt), bt)
        b, nb = bt.shape
        k_live = self.k_cache if k_live is None else k_live
        v_live = self.v_cache if v_live is None else v_live
        k = self._k_natural(k_live[bt]).to(self.dtype)
        v = v_live[bt].to(self.dtype)
        bs = k.shape[-2]
        k = k.permute(0, 2, 1, 3, 4).reshape(b, self.kv_heads_per_rank, nb * bs, -1)
        v = v.permute(0, 2, 1, 3, 4).reshape(b, self.kv_heads_per_rank, nb * bs, -1)
        return k, v

    def _attend(self, q, k, v, q_pos):
        """Torch causal attention. q [B, Tq, H, D], k/v [B, KVH, S, D], q_pos [B, Tq]."""
        b, tq = q.shape[:2]
        s = k.shape[2]
        k = k.repeat_interleave(self.groups, dim=1).float()
        v = v.repeat_interleave(self.groups, dim=1).float()
        qf = q.permute(0, 2, 1, 3).float()
        key_pos = torch.arange(s, device=q.device, dtype=q_pos.dtype)
        seen = key_pos.view(1, 1, s, 1) <= q_pos.amax(dim=-1).view(b, 1, 1, 1)
        v = torch.where(seen, v, torch.zeros_like(v))
        scores = (qf @ k.transpose(-1, -2)) * self.scaling
        allowed = key_pos.view(1, 1, 1, s) <= q_pos.view(b, 1, tq, 1)
        scores = torch.where(allowed, scores, torch.full_like(scores, MASK_VALUE))
        e = torch.exp(scores - scores.amax(dim=-1, keepdim=True))
        e = torch.where(allowed, e, torch.zeros_like(e))
        probs = e / e.sum(dim=-1, keepdim=True)
        out = (probs @ v).to(self.dtype)
        return out.permute(0, 2, 1, 3).reshape(b, tq, -1)

    def _finish(self, attn, x):
        gate = project_in(x, self.gate_proj_weight)
        out = attn * torch.sigmoid(gate)
        out = project_out(out.to(self.dtype), self.o_proj_weight)
        if self.world_size > 1:
            out = self.tp_group.all_reduce(out)
        return out

    # -- Forward -------------------------------------------------------------

    def forward(self, hidden_states, positions, cos_sin, attn_metadata, is_prefill):
        meta = attn_metadata[self.layer_name]
        cos, sin = cos_sin
        x = hidden_states.to(self.dtype)
        if is_prefill:
            return self._forward_prefill(x, positions, cos, sin, meta)
        return self._forward_decode(x, positions, cos, sin, meta)

    def _use_decode_kernel(self, x3d, block_table) -> bool:
        if self.kv_heads_per_rank != 1 or torch_forced("attn_dec"):
            return False
        return _can_use_attention_block_kernel(x3d, self.v_cache.squeeze(1), block_table)

    def _forward_decode(self, x, positions, cos, sin, meta):
        block_table = meta["block_table_tensor"]
        b = block_table.shape[0]
        t = x.shape[0]
        s = t // b
        if t != b * s:
            raise ValueError(f"Decode got {t} tokens for {b} requests.")
        x3d = x.view(b, s, self.hidden_size)
        # The scheduler pads the table with -1: point the pad entries at null block 0.
        table = block_table.to(torch.int32).clamp_min(0)
        if self.k_transposed:
            return self._forward_decode_kt(x, positions, cos, sin, meta, table, b, s)
        if not self._use_decode_kernel(x3d, table):
            q, k, v = self._project(x, cos, sin)
            self._write_cache(k, v, meta["slot_mapping"], meta["block_size"])
            kc, vc = self._gather_cache(block_table)
            attn = self._attend(
                q.view(b, s, self.heads_per_rank, self.head_dim), kc, vc, positions.view(b, s)
            )
            return self._finish(attn.reshape(t, -1), x)

        d, hpr, bsz = self.head_dim, self.heads_per_rank, meta["block_size"]
        half = d // 2

        def rope_input(c):
            c = c[:, :half].reshape(b, s, half).permute(2, 0, 1)
            return c.contiguous().to(self.dtype)

        mask = NF.gen_attention_decode_mask(
            pos_ids=positions.view(1, t).to(torch.float32),
            bs=b,
            q_head=hpr,
            s_active=s,
            s_prior=meta["max_blocks_per_seq"] * bsz,
            start_pos=None,
            block_len=bsz,
        )
        w_q, w_k = self._qk_gammas()
        out, k_new, v_new = NF.attention_decode(
            X=x3d,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=self.eps,
            rmsnorm_QK_pre_rope_W_Q=w_q,
            rmsnorm_QK_pre_rope_W_K=w_k,
            rmsnorm_QK_post_rope_enabled=False,
            cos=rope_input(cos),
            sin=rope_input(sin),
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=table,
            K_cache=self.k_cache.squeeze(1),
            V_cache=self.v_cache.squeeze(1),
            attention_mask=mask,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=False,
            W_out=None,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            k_scale=None,
            v_scale=None,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )
        # Without W_out the kernel gives [B, heads, D, S]; K_new is [D, B, S]
        # and V_new is [B, 1, S, D] for one KV head.
        attn = out.permute(0, 3, 1, 2).reshape(t, hpr * d)
        k_tok = k_new.permute(1, 2, 0).reshape(t, 1, d)
        v_tok = v_new.transpose(1, 2).reshape(t, 1, d)
        self._write_cache(k_tok, v_tok, meta["slot_mapping"], bsz)
        return self._finish(attn, x)

    def _forward_decode_kt(self, x, positions, cos, sin, meta, table, b, s):
        """Decode on the K^T cache layout: projection, cache write, then attn_decode."""
        t = x.shape[0]
        q, k, v = self._project(x, cos, sin)
        kc_live, vc_live = self._write_cache(k, v, meta["slot_mapping"], meta["block_size"])
        use_kernel = (
            s == 1
            and kernel_ok("attn_dec", x)
            and decode_kernel.kernel_supports(b, self.heads_per_rank, self.head_dim,
                                              self.kv_heads_per_rank, meta["block_size"])
        )
        if not use_kernel:
            kc, vc = self._gather_cache(table, kc_live, vc_live)
            attn = self._attend(q.view(b, s, self.heads_per_rank, self.head_dim), kc, vc, positions.view(b, s))
            return self._finish(attn.reshape(t, -1), x)
        # Tokens to attend: positions [0, pos]. A padded row (pos 0) attends one token,
        # which keeps it finite.
        lens = (positions.view(b).to(torch.int32) + 1).clamp_min(1)
        # A padded row has a table of -1 (the scheduler's padding).
        valid = meta["block_table_tensor"][:, 0] >= 0
        q_scaled = (q * self.scaling).to(self.dtype).contiguous()  # 1/16: exact in bf16
        # The kernel works on 1024-token blocks. A larger cache block (2048 with an FP8
        # cache: the hybrid page alignment doubles it) is r kernel blocks in a row.
        r = meta["block_size"] // decode_kernel.BLK
        if r > 1:
            sub = torch.arange(r, dtype=table.dtype, device=table.device)
            table = (table.unsqueeze(-1) * r + sub).reshape(b, -1)
        # Every id must be a real block: the kernel gathers by id with no bound check.
        table = table.clamp_max(self._kshape[0] * r - 1).contiguous()
        attn = decode_kernel.attn_decode(q_scaled, kc_live, vc_live, table, lens, valid)
        return self._finish(attn.reshape(t, self.q_size), x)

    def _use_segmented_kernel(self, q, meta) -> bool:
        segment = meta.get("kv_segment_size")
        if not segment or not kernel_ok("attn_seg", q):
            return False
        if seg_cte._wrapped_attention_segmented_cte is None:
            return False
        if not seg_cte.segmented_kernel_allowed():
            return False
        if self.head_dim > SEGMENTED_MAX_HEAD_DIM:
            return False
        if segment not in seg_cte.SUPPORTED_KV_SEGMENT_SIZES:
            return False
        block_size = meta["block_size"]
        if segment % block_size:
            return False
        split = K_SUB if self.k_transposed else SEGMENTED_KERNEL_BLOCK
        if block_size > split and block_size % split:
            return False
        return q.shape[0] % 128 == 0 and q.shape[0] % block_size == 0

    def _kernel_block_view(self, block_table, block_size, k_live=None, v_live=None):
        """The caches and table as blocks of at most SEGMENTED_KERNEL_BLOCK tokens.

        The segmented kernel puts one K block on the partitions (at most 128
        tokens) unless a load has a multiple of 16 blocks. A [N, 1, B, D] cache
        with one KV head per rank is contiguous per block, so a block of
        B = r * 128 tokens is r consecutive 128-token blocks: the view is free
        and block b becomes r * b + i.
        """
        n, heads, _, d = self._kshape
        k_live = self.k_cache if k_live is None else k_live
        v_live = self.v_cache if v_live is None else v_live
        if self.k_transposed:
            # [n * r, d, K_SUB] is the k_pre_transposed layout (num_blocks * kv_heads, d, block).
            self._check_kt_block(block_size)
            r = block_size // K_SUB
            k_cache = k_live.view(n * r, d, K_SUB)
            v_cache = v_live.view(n * r, 1, K_SUB, d)
            sub = torch.arange(r, device=block_table.device, dtype=torch.int32)
            table = block_table.to(torch.int32).clamp_min(0).unsqueeze(-1) * r + sub
            table = table.reshape(block_table.shape[0], -1).clamp_max(n * r - 1)
            return k_cache, v_cache, table, K_SUB
        if block_size <= SEGMENTED_KERNEL_BLOCK:
            return self.k_cache, self.v_cache, block_table.to(torch.int32), block_size
        r = block_size // SEGMENTED_KERNEL_BLOCK
        if heads != 1:
            raise ValueError("The block split needs one KV head per rank.")
        shape = (n * r, 1, SEGMENTED_KERNEL_BLOCK, d)
        k_cache, v_cache = self.k_cache.view(shape), self.v_cache.view(shape)
        sub = torch.arange(r, device=block_table.device, dtype=torch.int32)
        table = block_table.to(torch.int32).clamp_min(0).unsqueeze(-1) * r + sub
        return k_cache, v_cache, table.reshape(block_table.shape[0], -1), SEGMENTED_KERNEL_BLOCK

    def _segmented_cte(self, q, k_cache, v_cache, table, prior, kernel_block, segment):
        """One sequence of segmented-prefill attention: q [Nh, S, D] -> [Nh, S, D].
        The kernel DMAs ``prior`` (its cached prefix length) into a [1, 1] SBUF tile."""
        # 1/sqrt(256) = 1/16 is a power of two: the kernel folds it into its Q load.
        if self.k_transposed:  # the vendored CTE (seg_cte_kt), under a digest name
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            cte = wrap_nki(seg_cte_kt.qwen38_shim())
        else:
            cte = seg_cte._wrapped_attention_segmented_cte
        return cte[get_logical_nc_config()](
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            block_tables=table,
            prior_tokens=prior,
            block_size=kernel_block,
            prior_seg_size=segment,
            scale=self.scaling,
            tp_q=True,
            tp_out=False,
            sliding_window=None,
            sink=None,
            num_q_heads=self.heads_per_rank,
            k_pre_transposed=self.k_transposed,
            k_scale=None,
            v_scale=None,
            allow_vector_exp=False,
        )

    def _forward_prefill(self, x, positions, cos, sin, meta):
        t = x.shape[0]
        block_table = meta["block_table_tensor"]
        q, k, v = self._project(x, cos, sin)
        # Write the new K/V first: both attention paths read the chunk from the cache.
        kc_live, vc_live = self._write_cache(k, v, meta["slot_mapping"], meta["block_size"])
        if self._use_segmented_kernel(q, meta):
            rows = meta["cached_seq_len"].shape[0]
            if rows == 1:
                # The kernel DMAs prior_tokens into a [1, 1] SBUF tile.
                prior = meta["cached_seq_len"].reshape(1, 1).to(torch.int32).contiguous()
                k_cache, v_cache, table, kernel_block = self._kernel_block_view(
                    block_table, meta["block_size"], kc_live, vc_live
                )
                attn = self._segmented_cte(
                    q.transpose(0, 1).contiguous(), k_cache, v_cache, table, prior,
                    kernel_block, meta["kv_segment_size"],
                )  # [Nh, S, D]
                attn = attn.transpose(0, 1).reshape(t, self.q_size)
                return self._finish(attn, x)
            # Packed prefill (VLLM_NEURON_PACKED_PREFILL_ROWS): cached_seq_len is
            # [R, 1], one request per row of S = T / R tokens. The kernel takes
            # one sequence, so call it once per row.
            prior = meta["cached_seq_len"].to(torch.int32)
            k_cache, v_cache, table, kernel_block = self._kernel_block_view(
                block_table, meta["block_size"], kc_live, vc_live
            )
            seq = t // rows
            q_t = q.transpose(0, 1)  # [Nh, T, D]
            outs = []
            for r in range(rows):
                attn = self._segmented_cte(
                    q_t[:, r * seq : (r + 1) * seq].contiguous(),
                    k_cache,
                    v_cache,
                    table[r : r + 1].contiguous(),
                    prior[r : r + 1].contiguous(),
                    kernel_block,
                    meta["kv_segment_size"],
                )  # [Nh, S, D]
                outs.append(attn.transpose(0, 1).reshape(seq, self.q_size))
            return self._finish(torch.cat(outs, dim=0), x)

        rows = block_table.shape[0]
        seq = t // rows
        kc, vc = self._gather_cache(block_table, kc_live, vc_live)
        attn = self._attend(
            q.view(rows, seq, self.heads_per_rank, self.head_dim),
            kc,
            vc,
            positions.view(rows, seq),
        )
        return self._finish(attn.reshape(t, -1), x)

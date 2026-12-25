# SPDX-License-Identifier: Apache-2.0
"""Everything that the decode kernels take from the public NKI library (github.com/aws-neuron/nki-library), in one place.

README.md names the commit, and the patch that adds weight prefetching, FP8 activations and staged post-processing to its
expert gate/up projection."""

# ---- trace-unique buffer names (one counter a kernel trace: every user below must take the same one)
from nkilib.models.glm53_trn2.giga_kernel.core.utils.trace_names import reset_trace_names, unique_name  # noqa: F401
# ---- small utilities
from nkilib.models.glm53_trn2.giga_kernel.core.utils.kernel_assert import kernel_assert  # noqa: F401
from nkilib.models.glm53_trn2.giga_kernel.core.utils.kernel_helpers import div_ceil  # noqa: F401
from nkilib.models.glm53_trn2.giga_kernel.core.utils.tiled_range import TiledRange  # noqa: F401
# ---- attention projection primitives
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_proj_primitives import (  # noqa: F401
    load_gamma_broadcast,
    rmsnorm_inplace,
    transpose_into_k_tiles,
)
# ---- indexer: the global top-k merge of the per-lane candidates
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_topk_merge import indexer_topk_merge  # noqa: F401
# ---- head: norm, LM head and arg-max, put together with the sampling in head_sample.py
from nkilib.models.glm53_trn2.giga_kernel.core.mtp_tail import mtp_greedy_tail  # noqa: F401
# ---- residual lanes at LNC2 (the library's lane exchange and tile access pattern) and the head-row gather
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.mtp_rows import gather_head_rows  # noqa: F401
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.residual_stream import _tile_ap as tile_ap  # noqa: F401
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.residual_stream import load_lane_residual_lnc2  # noqa: F401

# ---- expert MLPs: the projections that expert_mlp.py is made of. The gate/up projection gets w8a8_quant.py as its hook
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.moe.moe_tkg import mlp_tkg_down_projection, mlp_tkg_gate_up_projection  # noqa: F401
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.moe.moe_tkg.all_expert_impl import _select_expert_params as select_expert_params  # noqa: F401
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.moe.moe_tkg.mlp_parameters import MLPExpertParameters, MLPParameters  # noqa: F401
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.moe.moe_tkg.mlp_tkg_constants import MLPTKGConstants  # noqa: F401
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.moe.moe_tkg.mlp_tkg_down_projection import process_down_projection  # noqa: F401
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.moe.moe_tkg.mlp_tkg_gate_up_projection import process_gate_up_projection  # noqa: F401
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.moe.moe_tkg.moe_tkg_affinity_masking import mask_expert_affinities  # noqa: F401
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.utils.allocator import SbufManager  # noqa: F401
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.utils.common_types import (  # noqa: F401
    ActFnType,
    DtypeMode,
    ExpertAffinityScaleMode,
    NormType,
    QuantizationType,
)
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.utils.logging import get_logger  # noqa: F401

if not hasattr(mlp_tkg_gate_up_projection, "prefetch_gate_up_tiles"):
    raise ImportError("nkilib does not have this package's patch, see README.md")
from deepseek_v41_neuron.gk import w8a8_quant  # noqa: E402,F401

mlp_tkg_gate_up_projection._w8a8 = w8a8_quant
from nkilib.experimental.deepseek_v32.deepseek_v3_router import DeepseekV3RouterShape  # noqa: F401
import importlib as _importlib

# (the package also exports a kernel named like its module: take the module by its dotted name)
_router = _importlib.import_module("nkilib.experimental.deepseek_v32.deepseek_v3_router.deepseek_v3_router")
from nkilib.experimental.deepseek_v32.deepseek_v3_router.deepseek_v3_router import _select_top_experts  # noqa: F401


class _StaticDma:
    """A module's ``nisa`` with ``dma_copy`` defaulting to descriptors made at compile time, for small loads from fixed
    addresses."""

    def __init__(self, nisa):
        self._nisa = nisa

    def __getattr__(self, name):
        return getattr(self._nisa, name)

    def dma_copy(self, *args, **kwargs):
        kwargs.setdefault("dge_mode", self._nisa.dge_mode.none)
        return self._nisa.dma_copy(*args, **kwargs)


def _add_selection_bias(*args, **kwargs):
    """The library router's selection-bias add, its bias load issued as a static DMA."""
    saved = _router.nisa
    _router.nisa = _StaticDma(saved)
    try:
        return _router._add_selection_bias(*args, **kwargs)
    finally:
        _router.nisa = saved



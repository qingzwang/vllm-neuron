# SPDX-License-Identifier: Apache-2.0
"""Host tier of the prompt pool (``--kv-offloading-size``) on vLLM Neuron's offloading connector.

The connector derives its copy regions from one [2, blocks, ...] key/value tensor a layer. The pool is a set of record
tensors of different widths, so its regions are given to the connector's worker directly.
"""

from __future__ import annotations

from vllm.distributed.kv_transfer import ensure_kv_transfer_initialized, get_kv_transfer_group, has_kv_transfer_group
from vllm.v1.worker.gpu.kv_connector import get_kv_connector


def connect(vllm_config, kv_cache_config, engine):
    """The connector the worker calls around each step; one that does nothing without a host tier."""
    ensure_kv_transfer_initialized(vllm_config, kv_cache_config)
    if has_kv_transfer_group():
        from vllm.v1.kv_offload.base import CanonicalKVCacheRef, CanonicalKVCaches, CanonicalKVCacheTensor

        from vllm_neuron.vllm.kv_connector.neuron_offloading_connector import register_async_output_drain

        group = get_kv_transfer_group()
        worker = getattr(group, "connector_worker", None)
        if worker is None or not hasattr(worker, "_init_worker"):
            raise ValueError("the only KV connector of this engine is CPU offloading (--kv-offloading-size)")

        def register(_):
            regions = engine.pool_regions()
            tensors = [CanonicalKVCacheTensor(tensor=r, page_size_bytes=r.shape[1]) for r in regions]
            refs = [
                CanonicalKVCacheRef(tensor_idx=i, page_size_bytes=r.shape[1], mapping=None)
                for i, r in enumerate(regions)
            ]
            worker._init_worker(CanonicalKVCaches(tensors=tensors, group_data_refs=[refs]))
            if worker.worker.xfer_mode != "sync":
                raise ValueError('set "xfer_mode": "sync" in kv_connector_extra_config')

        worker.register_kv_caches = register
        register_async_output_drain(group, engine.wait_for_prefill)
    return get_kv_connector(vllm_config, {})


def populate_host_tier() -> None:
    if has_kv_transfer_group():
        from vllm_neuron.vllm.kv_connector.neuron_offloading_connector import populate_host_tiers

        populate_host_tiers(get_kv_transfer_group())

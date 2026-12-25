# SPDX-License-Identifier: Apache-2.0
"""vLLM worker of one rank: turns the scheduler's output into calls of ``engine.Engine``."""

from __future__ import annotations

import logging
import os
import time
import zlib

import numpy as np
import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.worker_base import CompilationTimes

from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker

from . import kv_offload
from .engine import CONTEXT, PAGE, SLOT_MARGIN, SLOTS
from .gk.sampling import Sampling

logger = logging.getLogger(__name__)

WORLD = 64
RUNTIME_ENV = {
    "NEURON_SKIP_EFA_AFFINITY": "1",
    "NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS": "63",
    "NEURON_RT_IO_RING_CACHE_SIZE": "4",
    "NEURON_RT_DBG_INTRA_RDH_CHANNEL_BUFFER_SIZE": str(80 << 20),
    "NEURON_RT_EXPERIMENTAL_CC_CONTROL_FLOW_ENABLE": "1",
    "NEURON_RT_DBG_VECTOR_DGE_SKIP_NOTIF": "1",
    "NEURON_RT_XU_WORKER_ENABLE_LOW_LATENCY_COMPLETION": "0",
    "NEURON_RT_EXEC_TIMEOUT": "120",
    "UNSAFE_FP8FNCAST": "1",
    "MALLOC_MMAP_THRESHOLD_": "1048576",
    "MALLOC_TRIM_THRESHOLD_": "67108864",
}


class DeepseekV41Worker(NeuronWorker):
    def __init__(self, vllm_config, *args, **kwargs):
        parallel = vllm_config.parallel_config
        if parallel.world_size != WORLD or parallel.tensor_parallel_size != WORLD:
            raise ValueError(f"this engine needs --tensor-parallel-size {WORLD}, one rank a logical core")
        if vllm_config.scheduler_config.max_num_seqs > SLOTS:
            raise ValueError(f"--max-num-seqs is at most {SLOTS}, the slots of the decode kernel")
        if vllm_config.cache_config.block_size != PAGE:
            raise ValueError(f"--block-size must be {PAGE}")
        if vllm_config.model_config.max_model_len + SLOT_MARGIN > CONTEXT:
            raise ValueError(f"--max-model-len is at most {CONTEXT - SLOT_MARGIN}")
        if os.environ.get("NEURON_LOGICAL_NC_CONFIG") != "2":  # vllm_neuron sets its default, 1, when it is imported
            raise ValueError("set NEURON_LOGICAL_NC_CONFIG=2 in the server's environment: a rank is two physical cores")
        for name, value in RUNTIME_ENV.items():
            os.environ.setdefault(name, value)
        os.environ["DSV41_MODEL"] = vllm_config.model_config.model
        super().__init__(vllm_config, *args, **kwargs)
        self.engine = None
        self.kv_connector = None
        self.pending: dict[str, list[int]] = {}  # tokens not returned yet
        self.prompts: dict[str, tuple] = {}  # requests in prefill: tokens, pages, sampling, next position
        self.sampling: dict[str, Sampling] = {}

    # --- start-up
    def init_device(self) -> None:
        from vllm_neuron.vllm.patches.replica_mesh_patch import apply_replica_mesh_patches
        from vllm_neuron.vllm.patches.shm_reader_spin_patch import apply_shm_reader_spin_patch

        os.environ["OMP_NUM_THREADS"] = "1"
        torch.set_num_threads(1)
        torch.set_grad_enabled(False)
        apply_shm_reader_spin_patch(self.vllm_config.additional_config)
        apply_replica_mesh_patches()
        self._init_neuron_distributed_environment_and_runtime(
            self.vllm_config, self.rank, self.distributed_init_method, self.local_rank
        )
        self.device = torch.device(f"neuron:{self.local_rank}")

    def load_model(self) -> None:
        from .engine import Engine

        config = self.vllm_config.additional_config or {}
        cells = [list(range(WORLD))]
        group = torch.distributed.new_group(cells[0], backend="gloo")
        self.engine = Engine(
            self.rank,
            group,
            self.device,
            CONTEXT,
            synthetic_length=float(config.get("synthetic_acceptance_length", 0.0)),
        )
        self.engine.load()

    def get_model(self):
        return torch.nn.Module()

    def get_supported_tasks(self):
        return ("generate",)

    def get_kv_cache_spec(self):
        size = -(-self.engine.page_bytes() // PAGE)  # a token
        return {
            "prompt_pool": FullAttentionSpec(
                block_size=PAGE, num_kv_heads=1, head_size=size // 2, head_size_v=size - size // 2, dtype=torch.uint8
            )
        }

    def get_supported_kv_cache_layouts(self):
        return ["LBNHC"]

    def determine_available_memory(self) -> int:
        """The pool's size is a setting: what fits beside the weights was measured (README)."""
        config = self.vllm_config.additional_config or {}
        tokens = int(config.get("pool_tokens", 3 << 20))
        return (tokens // PAGE + 1) * self.get_kv_cache_spec()["prompt_pool"].page_size_bytes

    def initialize_from_config(self, kv_cache_config) -> None:
        self.engine.allocate_pool(kv_cache_config.num_blocks)
        self.kv_connector = kv_offload.connect(self.vllm_config, kv_cache_config, self.engine)

    def compile_or_warm_up_model(self) -> CompilationTimes:
        start = time.time()
        self.engine.warm_up()
        kv_offload.populate_host_tier()
        return CompilationTimes(language_model=time.time() - start, encoder=0.0)

    # --- serving
    def execute_model(self, scheduler_output):
        s = scheduler_output
        # Sets of strings iterate in a different order on each rank; the order of the releases decides the next slots
        for rid in sorted(s.finished_req_ids):
            self._forget(rid)
            self.sampling.pop(rid, None)
        for rid in sorted(s.preempted_req_ids or ()):
            self._forget(rid)
        if not s.num_scheduled_tokens:
            return self.kv_connector.no_forward(s)
        self.kv_connector.pre_forward(s)
        self._take_requests(s)
        chunks = [rid for rid in s.num_scheduled_tokens if rid in self.prompts]
        if len(chunks) < len(s.num_scheduled_tokens):
            for rid, tokens in self.engine.decode().items():
                self.pending[rid].extend(tokens)
        for rid in chunks:
            ids, pages, sampling, start = self.prompts[rid]
            end = start + s.num_scheduled_tokens[rid]
            token = self.engine.prefill(rid, ids, start, end, pages, sampling)
            if token is None:
                self.prompts[rid] = (ids, pages, sampling, end)
            else:
                del self.prompts[rid]
                self.pending[rid] = [token]
        order = list(s.num_scheduled_tokens)
        return ModelRunnerOutput(
            req_ids=order,
            req_id_to_index={rid: i for i, rid in enumerate(order)},
            sampled_token_ids=[self._take(rid) for rid in order],
            kv_connector_output=self.kv_connector.post_forward(s.finished_req_ids),
        )

    def _take(self, rid: str) -> list[int]:
        tokens = self.pending.get(rid)
        if not tokens:
            return []
        self.pending[rid] = []
        return tokens

    def _take_requests(self, s) -> None:
        for r in s.scheduled_new_reqs:
            self.sampling[r.req_id] = _sampling(r.req_id, r.sampling_params)
            self._start(r.req_id, r.prefill_token_ids or r.prompt_token_ids, r.block_ids, r.num_computed_tokens)
        cached = s.scheduled_cached_reqs
        for i, rid in enumerate(cached.req_ids):
            blocks = cached.new_block_ids[i]
            if rid in cached.resumed_req_ids:  # preempted before: its output is now part of the prompt
                self._start(rid, cached.all_token_ids[rid], blocks, cached.num_computed_tokens[i])
            elif rid in self.prompts and blocks is not None:
                self.prompts[rid][1].extend(blocks[0])

    def _start(self, rid: str, ids, blocks, computed: int) -> None:
        self._forget(rid)
        self.prompts[rid] = (np.asarray(ids, dtype=np.int64), list(blocks[0]), self.sampling[rid], computed)

    def _forget(self, rid: str) -> None:
        self.engine.release(rid)
        self.prompts.pop(rid, None)
        self.pending.pop(rid, None)

    def sample_tokens(self, grammar_output):
        raise RuntimeError("execute_model returns the tokens")

    def take_draft_token_ids(self):
        return None

    def shutdown(self) -> None:
        pass


def _sampling(rid: str, p) -> Sampling:
    seed = p.seed if p.seed is not None else zlib.crc32(rid.encode())
    return Sampling(p.temperature, p.top_p, p.top_k, p.min_p, seed)

# SPDX-License-Identifier: Apache-2.0
"""Mixed batching for the engine of this package: a step decodes every running request and advances at most
``prefills_per_step`` prompts by one chunk of up to ``prefill_chunk_tokens`` tokens (both in ``--additional-config``).

The KV pool holds prompts only. A finished prompt is copied into a slot of the decode kernel, and the KV of generated
tokens exists only there, so decoding takes no blocks and generated tokens never enter the prefix cache or the host tier
(``--kv-offloading-size``).
"""

from __future__ import annotations

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request

from .engine import CHUNK, PAGE


class DeepseekV41Scheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._decoding: dict[str, int] = {}  # request -> tokens whose KV is in the pool
        self._chunk_of_step = 0
        config = self.vllm_config.additional_config or {}
        self._chunks_per_step = int(config.get("prefills_per_step", 1))
        self._chunk = int(config.get("prefill_chunk_tokens", 8192))
        if not PAGE <= self._chunk <= CHUNK or self._chunk % PAGE:
            raise ValueError(f"prefill_chunk_tokens must be a multiple of {PAGE} up to {CHUNK}, got {self._chunk}")
        manager = self.kv_cache_manager
        allocate_slots = manager.allocate_slots

        def allocate(request, *args, **kwargs):
            if request.request_id in self._decoding:
                return manager.empty_kv_cache_blocks
            blocks = allocate_slots(request, *args, **kwargs)
            if blocks is not None and not kwargs.get("delay_cache_blocks"):  # set for a load from the host tier
                self._chunk_of_step += 1
            return blocks

        manager.allocate_slots = allocate
        self._limit_host_tier()

    def _limit_host_tier(self) -> None:
        offload = getattr(self.connector, "connector_scheduler", None)
        if offload is None:
            return
        offloadable_tokens = offload._calc_num_offloadable_tokens

        def limited(status, num_tokens):
            in_pool = self._decoding.get(status.req.request_id, num_tokens)
            return offloadable_tokens(status, min(num_tokens, in_pool))

        offload._calc_num_offloadable_tokens = limited

    def schedule(self, *args, **kwargs):
        self._chunk_of_step = 0
        output = super().schedule(*args, **kwargs)
        for request_id in output.finished_req_ids:  # the host tier has seen the finished requests now
            self._decoding.pop(request_id, None)
        return output

    def _reserve_prefill_lookahead(self, request: Request, num_computed_tokens: int, num_new_tokens: int) -> int:
        """Called with the size of every piece of work before it is scheduled."""
        if request.request_id in self._decoding:
            return num_new_tokens
        if self._chunk_of_step >= self._chunks_per_step:
            return 0
        end = num_computed_tokens + min(num_new_tokens, self._chunk)
        if end < request.num_tokens:  # only the last chunk may end inside a page
            end = end // PAGE * PAGE
        return max(end - num_computed_tokens, 0)

    def _update_after_schedule(self, scheduler_output) -> None:
        super()._update_after_schedule(scheduler_output)
        for request_id in scheduler_output.num_scheduled_tokens:
            request = self.requests[request_id]
            if not request.is_prefill_chunk and request_id not in self._decoding:
                self._decoding[request_id] = request.num_computed_tokens

    def update_from_output(self, scheduler_output, model_runner_output):
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        # A step returns zero to six tokens of a request, and the next one is always scheduled as one token
        for request_id in scheduler_output.num_scheduled_tokens:
            request = self.requests.get(request_id)
            if request is not None and request_id in self._decoding:
                request.num_computed_tokens = request.num_tokens - 1
        return outputs

    def _preempt_request(self, request: Request, *args, **kwargs) -> None:
        self._decoding.pop(request.request_id, None)
        super()._preempt_request(request, *args, **kwargs)

# SPDX-License-Identifier: Apache-2.0
"""The Neuron scheduler with neuron_config.mixed_prefill_rows: decodes and prompt rows share steps."""

import json

import numpy as np
import pytest
import torch
from vllm.config import CacheConfig, DeviceConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, SlidingWindowSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from vllm_neuron.vllm.core.scheduler import NeuronScheduler
from vllm_neuron.vllm.mixed_batch import build_mixed_layout

BLOCK, ROWS, DECODES, MAX_LEN = 128, 4, 32, 2048


@pytest.fixture
def make_scheduler(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    config = {
        "architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 64, "intermediate_size": 128,
        "num_attention_heads": 4, "num_hidden_layers": 1, "vocab_size": 512, "max_position_embeddings": MAX_LEN,
        "torch_dtype": "bfloat16",
    }  # fmt: skip
    (tmp_path / "config.json").write_text(json.dumps(config))

    def make(num_blocks=400, prefix_caching=True):
        vllm_config = VllmConfig(
            model_config=ModelConfig(model=str(tmp_path), skip_tokenizer_init=True, dtype="bfloat16"),
            cache_config=CacheConfig(block_size=BLOCK, enable_prefix_caching=prefix_caching),
            scheduler_config=SchedulerConfig(
                max_num_seqs=DECODES, max_num_batched_tokens=DECODES + 64 * ROWS, max_model_len=MAX_LEN,
                is_encoder_decoder=False, enable_chunked_prefill=True, async_scheduling=False,
            ),
            device_config=DeviceConfig("cpu"),
            additional_config={"neuron_config": {"mixed_prefill_rows": [ROWS], "num_seqs_buckets": [DECODES]}},
        )  # fmt: skip
        layout = dict(block_size=BLOCK, num_kv_heads=2, head_size=256, dtype=torch.bfloat16)
        groups = [
            KVCacheGroupSpec(["full"], FullAttentionSpec(**layout)),
            KVCacheGroupSpec(["sliding"], SlidingWindowSpec(**layout, sliding_window=1024)),
        ]
        vllm_config.cache_config.num_gpu_blocks = num_blocks
        init_none_hash(sha256)
        return NeuronScheduler(
            vllm_config=vllm_config,
            kv_cache_config=KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups),
            structured_output_manager=StructuredOutputManager(vllm_config),
            block_size=BLOCK,
            log_stats=True,
        )

    return make


def request(name, prompt, max_tokens=8):
    params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
    params.update_from_generation_config({}, 511)
    return Request(name, prompt, params, None, block_hasher=get_request_block_hasher(BLOCK, sha256))


def run(scheduler, max_steps=2000):
    """Run to completion. Returns per step {request: (computed, scheduled, is prefill)}; every step must fit the graph."""
    steps = []
    while scheduler.requests:
        assert len(steps) < max_steps, "the scheduler made no progress"
        out = scheduler.schedule()
        computed = {r.req_id: r.num_computed_tokens for r in out.scheduled_new_reqs}
        computed |= dict(zip(out.scheduled_cached_reqs.req_ids, out.scheduled_cached_reqs.num_computed_tokens))
        ids = list(out.num_scheduled_tokens)
        step, sampled = {}, []
        for i in ids:
            r, start, count = scheduler.requests[i], computed[i], out.num_scheduled_tokens[i]
            step[i] = (start, count, count > 1 or start + count < r.num_tokens or start < r.num_prompt_tokens)
            sampled.append([7] if start + count == r.num_tokens else [])
        arrays = [np.array([v[k] for v in step.values()]) for k in range(3)]
        build_mixed_layout(arrays[0], arrays[1], arrays[2].astype(bool), DECODES, ROWS)
        steps.append(step)
        scheduler.update_from_output(
            out, ModelRunnerOutput(req_ids=ids, req_id_to_index={n: k for k, n in enumerate(ids)}, sampled_token_ids=sampled)
        )
    return steps


def test_prefill_does_not_interrupt_decodes(make_scheduler):
    scheduler = make_scheduler()
    first = request("a", list(range(100)), max_tokens=30)
    scheduler.add_request(first)
    out_steps = []
    scheduler.add_request(request("b", list(range(500, 1500)), max_tokens=4))
    out_steps = run(scheduler)
    assert out_steps[0]["a"] == (0, 100, True)
    # "a" gets a token in every step until it is done, also while "b" prefills
    decode_steps = [s["a"] for s in out_steps[1:30]]
    assert [d[0] for d in decode_steps] == list(range(100, 129))
    prefill = [s["b"] for s in out_steps if "b" in s and s["b"][2]]
    assert sum(count for _, count, _ in prefill) == 1000
    assert all(count % 64 == 0 for _, count, _ in prefill[:-1])
    assert any("a" in s and "b" in s and s["b"][2] and not s["a"][2] for s in out_steps)


def test_many_requests_finish(make_scheduler):
    rng = np.random.default_rng(0)
    scheduler = make_scheduler()
    lengths = rng.integers(1, 1500, 60)
    for i, n in enumerate(lengths):
        scheduler.add_request(request(f"r{i}", rng.integers(0, 500, n).tolist(), max_tokens=int(rng.integers(1, 40))))
    steps = run(scheduler)
    assert max(sum(1 for v in s.values() if not v[2]) for s in steps) > 1


def test_prefix_cache_hit_skips_blocks(make_scheduler):
    scheduler = make_scheduler()
    prompt = list(range(300))
    scheduler.add_request(request("a", prompt))
    run(scheduler)
    scheduler.add_request(request("b", prompt))
    assert run(scheduler)[0]["b"] == (256, 44, True)


def test_preempted_request_resumes_on_rows(make_scheduler):
    scheduler = make_scheduler(num_blocks=40, prefix_caching=False)
    scheduler._max_kv_concurrent = DECODES  # overcommit the KV cache on purpose
    for i in range(8):
        scheduler.add_request(request(f"r{i}", list(range(i, i + 250)), max_tokens=150))
    steps = run(scheduler)
    assert sum(1 for s in steps for v in s.values() if v[0] == 0) > 8  # some prompts were computed again


def test_rejects_packed_prefill(make_scheduler, monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_PACKED_PREFILL_ROWS", "2")
    with pytest.raises(ValueError, match="mixed_prefill_rows"):
        make_scheduler()

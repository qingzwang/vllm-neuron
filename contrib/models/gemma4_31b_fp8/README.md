# Gemma 4 31B, FP8, on one Trainium2 chip

Text generation with [RedHatAI/gemma-4-31B-it-FP8-dynamic](https://huggingface.co/RedHatAI/gemma-4-31B-it-FP8-dynamic) on
the 8 NeuronCores of one Trainium2 chip. Prefill and decode share every step (*mixed batching*), so a long prompt does not
interrupt the requests that are generating.

## Usage

```bash
pip install -e contrib/models/gemma4_31b_fp8

NEURON_LOGICAL_NC_CONFIG=1 NEURON_VISIBLE_DEVICES=0-7 \
VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.55 VLLM_NEURON_MAX_KV_CONCURRENT=64 \
vllm serve RedHatAI/gemma-4-31B-it-FP8-dynamic \
  --tensor-parallel-size 8 --block-size 128 --max-model-len 4096 --max-num-seqs 64 --max-num-batched-tokens 1024 \
  --gpu-memory-utilization 0.85 \
  --additional-config '{"neuron_config": {"mixed_prefill_rows": [1, 3, 5], "num_seqs_buckets": [32, 64],
    "decode_context_length_buckets": [384, 512], "on_device_sampling_config": {"all_greedy": true}}}'
```

| Setting | Meaning |
|---|---|
| `mixed_prefill_rows` | Prefill rows of 64 tokens that a step may contain, one graph per value. More rows help short outputs. |
| `num_seqs_buckets` | Decode slots per step, multiples of 32. |
| `decode_context_length_buckets` | Context lengths with a graph of their own. `max-model-len` is always one. |
| `VLLM_NEURON_MAX_KV_CONCURRENT` | Requests admitted at a time. The default assumes that every request reaches `max-model-len`. |

On an instance without EFA devices, also set `NEURON_SKIP_EFA_AFFINITY=1`.

One graph is compiled per combination of the three lists. The model requires `--block-size 128` and on-device sampling.

## How it works

- A step has `T = B + 64 R` tokens: B decode tokens and R rows of 64 consecutive prompt tokens. The weights are read once
  per step for all of them.
- Weights and activations of the linear layers are FP8 (W8A8, the scheme of the checkpoint), as is the KV cache. The LM head
  is BF16.
- The framework part is `vllm_neuron/vllm/mixed_batch.py`. A model opts in with `supports_mixed_batch`.

## Compatibility

| vLLM Neuron | Instance | Chips | Status |
|---|---|---|---|
| 0.32.0.1.4.0 | trn2.48xlarge (1 of 16 chips used) | 1 | tested |

Text only. LoRA, speculative decoding and other tensor-parallel sizes are not supported.

## Results

`vllm bench serve --dataset-name random --ignore-eos --temperature 0 --seed 42`, `5 x concurrency` prompts, prefix caching on,
one server per table, concurrency 1 to 64 in order. As the seed is fixed, later runs reuse some prompts of earlier ones.

**Short prompts**, server as above. Prefix cache hit rate over the whole run: 50 %.

Output throughput in token/s:

| Input / output | c=1 | c=2 | c=4 | c=8 | c=16 | c=32 | c=64 |
|---|---|---|---|---|---|---|---|
| 256 / 32 | 32 | 60 | 115 | 201 | 342 | 521 | 621 |
| 256 / 128 | 33 | 65 | 128 | 251 | 484 | 904 | 1344 |
| 256 / 256 | 32 | 64 | 128 | 253 | 495 | 953 | 1423 |

Latency at concurrency 1 / 32 / 64, in ms:

| Input / output | TTFT p50 | TPOT p50 | ITL p99 |
|---|---|---|---|
| 256 / 32 | 75 / 280 / 940 | 30 / 46 / 70 | 30 / 73 / 83 |
| 256 / 128 | 58 / 212 / 237 | 30 / 33 / 45 | 30 / 71 / 80 |
| 256 / 256 | 60 / 225 / 251 | 31 / 32 / 44 | 32 / 75 / 85 |

Without cache hits (all prompts new, `--max-model-len 512`), 256 / 128 reaches 1125 token/s at concurrency 64.

**Long prompts**, with `--max-model-len 4736` and `"decode_context_length_buckets": [1408]`. Prefix cache hit rate over the
whole run: 13 %.

Output throughput in token/s:

| Input / output | c=1 | c=2 | c=4 | c=8 | c=16 | c=32 | c=64 |
|---|---|---|---|---|---|---|---|
| 1024 / 256 | 23 | 47 | 94 | 177 | 330 | 587 | 634 |
| 4096 / 512 | 19 | 40 | 79 | 141 | 253 | 347 | 316 |

Latency at concurrency 1 / 32 / 64, in ms:

| Input / output | TTFT p50 | TPOT p50 | ITL p99 |
|---|---|---|---|
| 1024 / 256 | 298 / 486 / 611 | 42 / 49 / 92 | 42 / 86 / 108 |
| 4096 / 512 | 1161 / 1467 / 37855 | 50 / 82 / 123 | 50 / 99 / 131 |

At 4096 / 512 the KV cache holds about 39 requests, so concurrency 64 is slower than 32: the rest wait, and the step still
has 64 decode slots. Prefer `--max-num-seqs 32` for such prompts.

GSM8K (1319 questions, zero-shot, chat template, greedy): **97.0 %** (1280 correct).

## Tests

```bash
pytest contrib/models/gemma4_31b_fp8/test/unit                                              # no device needed
NEURON_LOGICAL_NC_CONFIG=1 pytest contrib/models/gemma4_31b_fp8/test/integration/test_model.py -v -s   # one chip
```

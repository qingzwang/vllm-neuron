# DeepSeek-V4.1-Flash on one trn2.48xlarge

Text generation with [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) on the 16
Trainium2 chips of one instance: 16 requests at a time, contexts up to 1M tokens, speculative decoding with the model's own
DSpark drafter. Prefill and decode share the chips and every step (*mixed batching*).

The checkpoint is read as it is. Its FP4 experts stay in FP4 in device memory and are expanded where they are used; there is
no conversion step.

## Usage

The kernels use the public [NKI library](https://github.com/aws-neuron/nki-library) at a fixed commit, with a small patch:

```bash
git clone https://github.com/aws-neuron/nki-library
git -C nki-library checkout 7c9c5314a94c4e78c706d62c0237f6bfbcd8df3e
git -C nki-library apply "$PWD/contrib/models/deepseek_v41/third_party/nkilib.patch"
export PYTHONPATH=$PWD/nki-library/src/nkilib_src

pip install -e contrib/models/deepseek_v41
```

```bash
MODEL=/path/to/DeepSeek-V4.1-Flash   # the whole repository, with its inference/ directory

export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=3600   # the first start compiles for longer than vLLM waits by default

vllm serve $MODEL --served-model-name deepseek-ai/DeepSeek-V4.1-Flash \
  --worker-cls deepseek_v41_neuron.worker.DeepseekV41Worker \
  --scheduler-cls deepseek_v41_neuron.scheduler.DeepseekV41Scheduler \
  --tensor-parallel-size 64 --max-num-seqs 16 --max-model-len 1048064 --block-size 512 \
  --max-num-batched-tokens 16480 --no-async-scheduling --enable-prefix-caching \
  --hf-overrides '{"quantization_config": null}' \
  --reasoning-parser deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --kv-offloading-size 545 \
  --additional-config '{"pool_tokens": 3145728, "prefill_chunk_tokens": 8192}'
```

The first start takes about 25 minutes, most of it compiling; later ones load the programs from the cache and take about 7.

| `--additional-config` | Meaning |
|---|---|
| `pool_tokens` | Prompt tokens whose KV the devices hold, for running prompts and the prefix cache. Default 3M. |
| `prefill_chunk_tokens` | Prompt tokens that a step may prefill, a multiple of 512 up to 16384. Default 8192. A larger chunk finishes long prompts sooner and delays the running requests more. |
| `synthetic_acceptance_length` | Benchmarks only: accept drafts so that a step yields this many tokens on average, whatever they are. The text is then meaningless. |

`--kv-offloading-size` (GiB of host memory) keeps the KV of evicted prompts.

Temperature and seed work on the device; `top_k`, `top_p` and `min_p` are applied on the host and slow all requests of a step
down. Penalties, logprobs, structured output and LoRA are not supported.

## How it works

- **Decode** (`gk/`): the whole target model is one kernel, the drafter another. A step takes each request's last token and 5
  drafts. Every request has one chip for its attention and KV; the experts are spread over all chips.
- **Experts:** a chip holds 24 of a layer's 384 experts, a quarter of each on every rank. Only the experts that a token of the
  step selects are loaded and computed. The GpSimd engine expands FP4 to FP8 with the block scales applied (`gk/fp4.py`).
- **Prefill** (`cp/`, `pf/`): one prompt chunk at a time on all 64 ranks, tensor parallel in a chip and context parallel over
  the chips. The KV goes to a pool of 512-token pages that prompts with the same prefix share. After its last chunk a prompt
  moves to a decode slot (`handoff.py`).
- **Mixed batching** (`scheduler.py`): a step decodes all running requests and then advances one prompt by one chunk.
- **Precision:** weights as in the checkpoint, FP4 experts and FP8 for the rest. The experts' inputs are FP8, their gated
  products and the attention BF16, the compressed KV FP8.

## Compatibility

| vLLM Neuron | Instance | Chips | Status |
|---|---|---|---|
| 0.32.0.1.4.0 | trn2.48xlarge | 16 | tested |

## Results

Measured on one trn2.48xlarge with the command above.

**Accuracy** (greedy, thinking off, drafts accepted as the model decides, 16 requests at a time):

| GSM8K (1,319) | MMLU-Pro (1,000 questions) |
|---|---|
| 96.97 | 84.6 |

**AgentX** (multi-turn agent traces with contexts up to 1M tokens, one hour a point, a fresh server each, host KV on). These
points use `synthetic_acceptance_length` 3.51, so speeds depend on that assumption and not on the drafter's real acceptance.

| Concurrency | User speed P90 / P50, tok/s | Output, tok/s | Input + output a chip, tok/s | TTFT mean / P50 / P90, s | Requests ok / failed |
|---|---|---|---|---|---|
| 1 | 105.57 / 115.39 | 86.1 | 656 | 0.94 / 0.87 / 1.36 | 190 / 0 |
| 4 | 98.27 / 111.85 | 153.2 | 1,302 | 0.87 / 0.58 / 1.84 | 449 / 0 |
| 8 | 79.35 / 100.97 | 301.4 | 2,336 | 0.81 / 0.61 / 1.48 | 1,030 / 0 |
| 16 | 57.93 / 82.30 | 528.0 | 4,471 | 1.05 / 0.69 / 1.93 | 2,044 / 0 |
| 24 | 48.58 / 68.99 | 749.6 | 6,658 | 2.31 / 1.18 / 5.89 | 2,763 / 0 |
| 32 | 38.38 / 58.38 | 734.5 | 6,713 | 11.79 / 10.94 / 25.69 | 2,784 / 2 |

P90 user speed is the speed that 90 % of the requests reach or exceed. Input tokens include those served from the prefix
cache. At 32 the KV pool on the devices is full and requests queue; about 24 is the useful limit. The two failures at 32 were
connections reset while the client was sending the request.

## Tests

```bash
pytest contrib/models/deepseek_v41/test/unit
```

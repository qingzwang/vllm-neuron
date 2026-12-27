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
pip install "fastokens>=0.2.0"
```

```bash
MODEL=/path/to/DeepSeek-V4.1-Flash   # the whole repository, with its inference/ directory

export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=3600   # the first start compiles for longer than vLLM waits by default
export VLLM_USE_FASTOKENS=1               # a faster tokenizer with the same tokens; matters for long conversations
export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=3600  # the default, 5 s, resets clients that send on a connection just being closed

vllm serve $MODEL --served-model-name deepseek-ai/DeepSeek-V4.1-Flash \
  --worker-cls deepseek_v41_neuron.worker.DeepseekV41Worker \
  --scheduler-cls deepseek_v41_neuron.scheduler.DeepseekV41Scheduler \
  --tensor-parallel-size 64 --max-num-seqs 16 --max-model-len 1048064 --block-size 512 \
  --max-num-batched-tokens 16480 --no-async-scheduling --enable-prefix-caching \
  --hf-overrides '{"quantization_config": null}' \
  --reasoning-parser deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --kv-offloading-size 545 \
  --additional-config '{"pool_tokens": 9437184, "prefill_chunk_tokens": 8192}'
```

The first start takes about 25 minutes, most of it compiling; later ones load the programs from the cache and take about 7.

| `--additional-config` | Meaning |
|---|---|
| `pool_tokens` | Prompt tokens whose KV the devices hold, for running prompts and the prefix cache; 1M take 0.35 GiB a core. Default 9M. |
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
- **Key search** (`cp/kernels/tail_index_cp.py`): every query looks for its best 512 of all context keys. The heads share the
  keys, so the heads of a rank's few queries are packed side by side into the 128 columns of one matmul.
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
| 97.04 | 84.6 |

**AgentX** (multi-turn agent traces with contexts up to 1M tokens, one hour a point, a fresh server each, host KV on). These
points add `"synthetic_acceptance_length": 3.51` to `--additional-config`, so speeds depend on that assumption and not on the
drafter's real acceptance.

| Concurrency | User speed P90 / P50, tok/s | Output, tok/s | Input + output a chip, tok/s | TTFT mean / P50 / P90, s | Requests ok / failed |
|---|---|---|---|---|---|
| 4 | 97.59 / 111.98 | 155.2 | 1,329 | 0.41 / 0.31 / 0.66 | 456 / 0 |
| 8 | 82.89 / 102.90 | 307.0 | 2,396 | 0.41 / 0.31 / 0.64 | 1,039 / 0 |
| 16 | 63.79 / 86.22 | 546.1 | 4,651 | 0.51 / 0.34 / 0.80 | 2,098 / 0 |
| 24 | 58.72 / 78.13 | 807.2 | 7,207 | 1.28 / 0.48 / 3.65 | 2,939 / 0 |
| 32 | 55.52 / 72.14 | 929.8 | 8,920 | 3.82 / 0.86 / 12.48 | 3,421 / 0 |

P90 user speed is the speed that 90 % of the requests reach or exceed. Input tokens include those served from the prefix
cache. At 32 more requests arrive than the 16 decode slots take, so some wait and the TTFT rises.

## Tests

```bash
pytest contrib/models/deepseek_v41/test/unit
```

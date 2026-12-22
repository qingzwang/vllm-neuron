# Qwen3.8-27B on Trainium2: load-test report

Final results of the tested configuration (`scripts/serve.sh`) on one and on
two Trainium2 chips of a `trn2.48xlarge`, vLLM Neuron 0.32.0.1.3.0 (SDK 2.34).

## Setup

| | 1 chip | 2 chips |
|---|---|---|
| Servers | 1 x TP 4 at LNC 2 (logical cores 0-3) | 2 x TP 4 at LNC 2 (cores 0-3 and 4-7), data parallel |
| Front end | the server | `scripts/lb.py`: least-busy HTTP proxy (fewest requests in flight) |
| Start | `scripts/serve.sh <model dir> 8000` | `scripts/serve_dp2.sh <model dir>` (proxy on 8000) |

Each server: FP8 KV cache (K^T layout), FP16 recurrent state, W8A16 MLP,
1024-token blocks with prefix caching, prefill buckets 1024 / 2048 / 4096,
decode buckets 32-128 rows, max 128 sequences, max model length 16384,
greedy on-device sampling. Packed prefill is off.

## Load test

`scripts/run_perf.sh 8000` runs:

```bash
evalscope perf --parallel 40 60 80 100 150 200 250 300 \
  --number 200 240 320 500 600 800 1000 1200 \
  --model qwen3.8-27b --url http://127.0.0.1:8000/v1/chat/completions \
  --api-key EMPTY --api openai --dataset random \
  --max-tokens 300 --min-tokens 300 --prefix-length 12000 \
  --min-prompt-length 700 --max-prompt-length 1000 \
  --tokenizer-path Qwen/Qwen2.5-0.5B-Instruct --extra-args '{"ignore_eos": true}'
```

Prompts average 14.8k tokens (model tokenizer) and share a 14.6k-token prefix;
the prefix-cache hit rate is ~95 %, so each request computes ~500 new tokens
and generates exactly 300.

## Results

0 failed requests at every level. Output throughput, time to first token
(average / P99) and time per output token (average):

| Concurrency | Requests | 1 chip tok/s | 1 chip TTFT avg / P99 (s) | 1 chip TPOT (ms) | 2 chips tok/s | 2 chips TTFT avg / P99 (s) | 2 chips TPOT (ms) | 2 / 1 |
|---|---|---|---|---|---|---|---|---|
| 40 | 200 | 425.4 | 6.55 / 14.15 | 72.3 | 605.7 | 3.67 / 8.63 | 53.7 | 1.42 x |
| 60 | 240 | 492.3 | 9.58 / 20.03 | 90.0 | 783.4 | 5.34 / 11.63 | 58.8 | 1.59 x |
| 80 | 320 | 537.5 | 12.59 / 25.68 | 106.9 | 847.2 | 6.68 / 14.33 | 72.2 | 1.58 x |
| 100 | 500 | 527.4 | 14.95 / 29.98 | 139.8 | 902.3 | 8.02 / 16.98 | 83.9 | 1.71 x |
| 150 | 600 | 572.5 | 28.23 / 72.87 | 151.0 | 1035.9 | 11.72 / 24.03 | 105.0 | 1.81 x |
| 200 | 800 | 572.8 | 51.02 / 86.76 | 152.1 | 1048.8 | 15.20 / 30.76 | 139.9 | 1.83 x |
| 250 | 1000 | 569.7 | 74.60 / 103.08 | 157.5 | 1140.7 | 19.09 / 38.04 | 154.9 | 2.00 x |
| 300 | 1200 | 572.0 | 97.79 / 146.05 | 154.8 | 1026.6 | 29.58 / 73.86 | 153.3 | 1.79 x |

* One chip saturates at ~570 output tokens/s from 150 concurrent requests on;
  two chips reach 1.0-1.14k tokens/s.
* TTFT is mostly queueing: a prefill step pauses the decodes and runs one
  request (~0.29 s per 1024-token step), so a wave of N arrivals waits about
  N x 0.29 / 2 s for its first token. Mixed prefill + decode batches are not
  supported.

## Accuracy

GSM8K, 1319 questions, `scripts/run_gsm8k.sh 8000` (evalscope, chat template,
temperature 0, max_tokens 6000), one chip:

| Configuration | Accuracy |
|---|---|
| BF16 weights, BF16 KV cache, FP32 recurrent state (reference) | 97.65 % (1288/1319) |
| Tested configuration (`scripts/serve.sh`) | 97.65 % (1288/1319) |

## Reproduce

```bash
pip install -e contrib/models/qwen3_8_27b
pip install evalscope[perf]                       # load-test client (also provides aiohttp)

# 1 chip
contrib/models/qwen3_8_27b/scripts/serve.sh /path/to/Qwen3.8-27B 8000
contrib/models/qwen3_8_27b/scripts/run_perf.sh 8000 ./perf_1chip

# 2 chips (servers on 8001/8002, proxy on 8000)
contrib/models/qwen3_8_27b/scripts/serve_dp2.sh /path/to/Qwen3.8-27B
contrib/models/qwen3_8_27b/scripts/run_perf.sh 8000 ./perf_2chips

# accuracy
contrib/models/qwen3_8_27b/scripts/run_gsm8k.sh 8000 ./gsm8k
```

The first start compiles every graph (about 40 minutes); later starts reuse
the compiled graphs.

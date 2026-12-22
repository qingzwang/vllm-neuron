# Qwen3.8-27B (Text) on one Trainium2 chip

Serve the text model of `Qwen/Qwen3.8-27B` (architecture
`Qwen3_5ForConditionalGeneration`) with vLLM on AWS Trainium2 through the
`vllm-neuron` plugin, on **one Trainium2 chip** (tensor parallelism 4 at LNC 2).
The decoder has 64 layers: 48 Gated DeltaNet (GDN) linear-attention layers and
16 gated full-attention layers (24 query heads, 4 KV heads, head dim 256), each
with a dense MLP (hidden 5120, intermediate 17408). The vision tower is not
implemented: the model takes text in and gives text out.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The results below record exactly what was
> tested.

## Usage

```bash
pip install -e contrib/models/qwen3_8_27b
contrib/models/qwen3_8_27b/scripts/serve.sh /path/to/Qwen3.8-27B 8000
```

The install makes `src/` importable as the `qwen3_8_27b_neuron` package and
adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers the
architecture. `scripts/serve.sh` holds the tested configuration (`scripts/serve_dp2.sh`
starts one server per chip on two chips behind a proxy); the first start
compiles every graph (about 40 minutes), later starts reuse the NEFF cache.
Set `NEURON_VISIBLE_DEVICES` to the chip's four logical cores (default `0-3`).

### Tested configuration

| Item | Setting |
|---|---|
| Parallelism | TP 4, LNC 2 (one chip) |
| KV cache | FP8 (e4m3, scale 1), K stored transposed (K^T, 512-token sub-blocks), NKI cache-write kernel |
| Recurrent (GDN) state | FP16 storage (`QWEN38_SSM_STATE_DTYPE=float16`), recurrence in FP32 |
| MLP | W8A16 for decode (`QWEN38_FP8_MLP=1`); prefill dequantizes to BF16 |
| Blocks | 1024 tokens, prefix caching on, `--mamba-cache-mode align` |
| Buckets | prefill 1024 / 2048 / 4096 tokens, KV segment 4096, decode 32 / 48 / 64 / 80 / 96 / 128 rows |
| Limits | `--max-model-len 16384`, `--max-num-seqs 128`, `VLLM_NEURON_MAX_KV_CONCURRENT=128`, KV budget cap 0.45 |
| Sampling | on-device, `all_greedy` |

### Model environment variables

| Variable | Default | Meaning |
|---|---|---|
| `QWEN38_FP8_MLP` | 0 | 1: per-channel FP8 MLP weights (W8A16 decode) |
| `QWEN38_SSM_STATE_DTYPE` | checkpoint (`mamba_ssm_dtype`) | storage dtype of the recurrent state (`float16` tested) |
| `QWEN38_KT_LAYOUT` | 1 | K^T cache layout for the attention kernels |
| `QWEN38_KV_WRITE` | 1 | NKI kernel for the K/V cache write |
| `QWEN38_DECODE_KERNEL` | 1 | fused decode kernels (attention, GDN) |
| `QWEN38_TORCH_KERNELS` | empty | comma list of kernel paths forced to torch (debugging) |

### Changes to vllm-neuron in this branch

* `VLLM_NEURON_FP8_KV_SEGMENTED=1`: allow explicit `kv_segment_size_buckets`
  with an FP8 KV cache when the model reads the cache itself (here the K^T
  layout passed as `k_pre_transposed`).
* `VLLM_NEURON_MAX_KV_CONCURRENT=N`: an admission cap in requests that replaces
  the worst-case cap (KV tokens / max_model_len). With shared prefixes a request
  holds far fewer blocks than max_model_len.
* `VLLM_NEURON_PACKED_PREFILL_ROWS=R` (opt-in, power of two; default 1 = off):
  packed prefill. Up to R requests share one prefill step, each as a row of the
  smallest prefill bucket (rows of 1024 tokens here); graphs of R*1024 tokens
  and R rows (R = 2, 4, ...) are compiled in addition to the single-row buckets.
  The scheduler caps a packed request's chunk at that width
  (`long_prefill_token_threshold`, applied only when more than one request is
  eligible). It also lets requests that hit the same cached recurrent state
  block share a step: vLLM's `MambaManager` otherwise defers them (it records
  the hit blocks of a new request as cached in this step), which serializes
  every request with a common prefix. The Neuron runner only reads the hit
  page, so the shared read is safe. Off in the reported results: in the load
  test each request has only ~500 new tokens, so a 1024-token row is half
  padding, and packing (`=4`) gained only 1-6 % throughput (+6 % at
  concurrency 250-300, 606 vs 572 tok/s) with 0-6 % lower average TTFT.
  GSM8K with packing on: 1286/1319 (97.5 %, vs 1288/1319 off).

## Results

See [REPORT.md](REPORT.md) for the load test on one and two chips, the GSM8K
accuracy and the commands to reproduce them. In short: one chip saturates at
~570 output tokens/s, two chips (data parallel behind `scripts/lb.py`) reach
1.0-1.14k tokens/s, and GSM8K is 97.65 %, the same as the BF16 reference.
Prefill/decode disaggregation is not available on this setup: the Neuron NIXL
connector does not support hybrid (Mamba) caches.

## Not supported

* Mixed prefill + decode batches (chunked prefill next to decodes): a prefill
  step pauses the decodes.
* Image / video input, MTP speculative decoding.

## Tests

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen3_8_27b/test/unit -q
```

CPU tests compare a tiny model against HF `Qwen3_5ForCausalLM` in FP32
(one-step and chunked prefill, decode with pad rows, prefix-cache checkpoint
resume, packed prefill of two requests) at TP 1/2/4, plus the FP8 MLP path.

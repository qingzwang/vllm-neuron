#!/bin/bash
# Serve Qwen3.8-27B on one Trainium2 chip (TP 4 at LNC 2) with the tested configuration:
# FP8 KV cache (K^T layout, NKI cache write), FP16 recurrent state, W8A16 MLP, 1024-token blocks.
#
# Usage: serve.sh <model dir> [port]
#   NEURON_VISIBLE_DEVICES selects the chip's four logical cores (default 0-3); run one
#   instance per chip and put a load balancer in front for data parallelism.
set -e
MODEL=${1:?usage: serve.sh <model dir> [port]}
PORT=${2:-8000}

export NEURON_LOGICAL_NC_CONFIG=2 VLLM_NEURON_BACKEND=neuron_native
export NEURON_VISIBLE_DEVICES=${NEURON_VISIBLE_DEVICES:-0-3}
# The first start compiles every graph (about 40 minutes); raise the timeouts.
export VLLM_ENGINE_READY_TIMEOUT_S=14400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
  VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200
# Two servers on one host need separate vLLM cache roots (the compiled NEFFs are still shared).
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$HOME/.cache/vllm-qwen38-$PORT}

# Model options (see README.md):
export QWEN38_FP8_MLP=1                 # W8A16 MLP
export QWEN38_SSM_STATE_DTYPE=float16   # recurrent state in FP16 (the recurrence runs in FP32)
# vllm-neuron options of this branch:
export VLLM_NEURON_FP8_KV_SEGMENTED=1   # the model reads the FP8 K^T cache in segmented prefill
export VLLM_NEURON_MAX_KV_CONCURRENT=128  # admission cap in requests (shared prefixes)
export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.45
# Opt-in packed prefill (README.md); off in the reported results:
# export VLLM_NEURON_PACKED_PREFILL_ROWS=4

exec vllm serve "$MODEL" \
  --served-model-name qwen3.8-27b --port "$PORT" \
  --dtype bfloat16 --tensor-parallel-size 4 \
  --max-model-len 16384 --max-num-batched-tokens 4096 --max-num-seqs 128 \
  --block-size 1024 --kv-cache-dtype fp8 \
  --enable-prefix-caching --mamba-cache-mode align \
  --no-async-scheduling --generation-config vllm \
  --additional-config '{"logical_nc_config": 2, "neuron_config": {
      "on_device_sampling_config": {"all_greedy": true},
      "num_batched_tokens_buckets": [1024, 2048, 4096],
      "kv_segment_size_buckets": [4096],
      "num_seqs_buckets": [32, 48, 64, 80, 96, 128]}}'

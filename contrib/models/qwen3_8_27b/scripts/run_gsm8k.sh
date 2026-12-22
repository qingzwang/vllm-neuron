#!/bin/bash
# GSM8K (1319 questions) of REPORT.md. Usage: run_gsm8k.sh [port] [work dir]
PORT=${1:-8000}; OUT=${2:-./gsm8k_$PORT}
evalscope eval --model qwen3.8-27b --api-url "http://127.0.0.1:$PORT/v1" --api-key EMPTY \
  --eval-type openai_api --datasets gsm8k --eval-batch-size 128 \
  --generation-config '{"max_tokens": 6000, "temperature": 0.0}' --work-dir "$OUT"

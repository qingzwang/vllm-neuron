#!/bin/bash
# The load test of REPORT.md against a local server (or the DP proxy).
# Usage: run_perf.sh [port] [output dir]
PORT=${1:-8000}; OUT=${2:-./perf_$PORT}
evalscope perf --parallel 40 60 80 100 150 200 250 300 \
  --number 200 240 320 500 600 800 1000 1200 \
  --model qwen3.8-27b --url "http://127.0.0.1:$PORT/v1/chat/completions" \
  --api-key EMPTY --api openai --dataset random \
  --max-tokens 300 --min-tokens 300 --prefix-length 12000 \
  --min-prompt-length 700 --max-prompt-length 1000 \
  --tokenizer-path Qwen/Qwen2.5-0.5B-Instruct \
  --extra-args '{"ignore_eos": true}' --outputs-dir "$OUT"

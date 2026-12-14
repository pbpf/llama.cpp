#!/bin/bash
set -u
OLD=/opt/llama/bin
NEW=/home/benchmark/llama-v1.1.1-opt/build-native2/bin
QWEN4=/opt/llama/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
QWEN08=/opt/llama/models/Qwen3.5-0.8B-Q4_K_M.gguf
GEMMA=/opt/llama/models/gemma-4-E4B-it-ultra-uncensored-heretic-Q4_K_M.gguf

for tag in old new; do
  if [ "$tag" = old ]; then B=$OLD/llama-bench; else B=$NEW/llama-bench; fi
  echo "===== $tag : $B ====="
  "$B" -m "$QWEN4"  -t 8 -ngl 0 -p 0   -n 16 -r 1 2>&1 | grep -E '^\| qwen|build:'
  "$B" -m "$QWEN08" -t 8 -ngl 0 -p 128 -n 64 -r 2 2>&1 | grep -E '^\| qwen|build:'
  "$B" -m "$GEMMA"  -t 8 -ngl 0 -p 64  -n 32 -r 1 2>&1 | grep -E '^\| gemma|build:'
done

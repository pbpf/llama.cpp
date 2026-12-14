#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
model=/opt/llama/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf

exec env -i PATH=/usr/local/cuda-13.0/bin:/usr/bin:/bin "HOME=$HOME" LANG=C.UTF-8 \
  "$repo/build-sm75/bin/llama-server" \
  --model "$model" --alias Qwen4-35B-A3B-text-think \
  --ctx-size 131072 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
  --cpu-moe --n-gpu-layers all --threads 8 --batch-size 2048 --ubatch-size 512 \
  --parallel 1 --kv-unified --moe-cache-mib 896 --moe-cache-cpu-share 0.9 \
  --backend-sampling --spec-type none --cache-ram 16384 --cache-reuse 256 \
  --temp 0.7 --top-p 0.95 --top-k 20 --n-predict 16384 \
  --host 127.0.0.1 --port "${QWEN4_PORT:-8091}" --no-webui "$@"

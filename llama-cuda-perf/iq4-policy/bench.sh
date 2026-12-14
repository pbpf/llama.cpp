#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
label=$1
variant=$2
shift 2
extra=()
for key in VRAM_SPIN LLAMA_MOE_PREFETCH_MIB PRIVATE_FIRST_SHARD TG_TAPE TG_FIXED_INPUT TG_POLICY TG_STATS LLAMA_MOE_CACHE_ADAPTIVE LLAMA_VRAM_DIAG LLAMA_VRAM_TEST GGML_CUDA_POOL_DEBUG GGML_COMPACT_INDEXER; do
  if [[ -v "$key" ]]; then extra+=("$key=${!key}"); fi
done
env -i "${extra[@]}" HOME=/home/benchmark LANG=C.UTF-8 PATH=/usr/local/bin:/usr/local/cuda-13.0/bin:/usr/bin:/bin \
 python3 -Bu benchmark.py "$label" "$PWD/$variant/bin/llama-server" --no-spec --q8-rows 8 --skip-gpu-misses --compact-cpu-ids --fuse-cpu-experts --expert-threads 8 --prefetch-expert-rows 8 --overlap-shared --register-host --n-predict 192 "$@"

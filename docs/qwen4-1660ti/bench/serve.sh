#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: bash serve.sh /path/to/llama-server /path/to/first-shard.gguf" >&2
    exit 2
fi
test -x "$1"
test -r "$2"
unset LD_LIBRARY_PATH LD_PRELOAD LD_AUDIT CUDA_HOME CUDA_PATH CUDAToolkit_ROOT
unset LLAMA_ARG_MODEL LLAMA_ARG_REASONING LLAMA_ARG_THINK_BUDGET
export GGML_CUDA_TU116_Q8_ROWS=8 GGML_CUDA_REGISTER_HOST=1 GGML_COMPACT_INDEXER=1
export LLAMA_MOE_CACHE_SKIP_GPU_MISSES=1 LLAMA_MOE_CACHE_COMPACT_CPU_IDS=1
export GGML_CPU_FUSE_SINGLE_TOKEN_EXPERTS=1 GGML_CPU_SINGLE_TOKEN_EXPERT_THREADS=6
export GGML_CPU_EXPERT_PREFETCH_ROWS="${GGML_CPU_EXPERT_PREFETCH_ROWS:-8}" LLAMA_MOE_CACHE_OVERLAP_SHARED=1
export LLAMA_MOE_CACHE_ADAPTIVE=1 LLAMA_MOE_PREFETCH_MIB="${LLAMA_MOE_PREFETCH_MIB:-32}"
extra=()
if [[ ${GGML_LAB_PIN_CORES:-0} = 1 ]]; then
    extra+=(--cpu-mask 0x3f --cpu-strict 1 --cpu-mask-batch 0xfff --cpu-strict-batch 0)
fi
if [[ -n "${TG_ACTUAL_SAMPLES:-}" ]]; then
    export LD_PRELOAD="$(cd "$(dirname "$0")" && pwd)/sample-tape.so"
fi
exec "$1" --model "$2" --alias Qwen4-35B-A3B-text-think \
    --host 127.0.0.1 --port "${PORT:-18081}" --no-webui -lv 4 \
    --ctx-size 131072 --batch-size 2048 --ubatch-size 512 \
    --threads 6 --threads-batch 8 --poll 1 --poll-batch "${GGML_LAB_POLL_BATCH:-1}" \
    --parallel 1 --kv-unified --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
    --cpu-moe --n-gpu-layers all --moe-cache-mib 1280 --moe-cache-cpu-share 0.9 \
    --cache-reuse 256 --cache-ram 16384 --backend-sampling --spec-type none --reasoning on --jinja \
    --temp 0.7 --top-p 0.95 --top-k 20 --n-predict 16384 "${extra[@]}"

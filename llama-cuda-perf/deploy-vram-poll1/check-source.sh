#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/usr/local/cuda-13.0/bin:/usr/bin:/bin
mapfile -t targets < <(ninja -C repo-build -t targets all |grep -E '(/(mmvq.cu|mmq.cu|ggml-cuda.cu|llama-moe-cache.cpp|llama-context.cpp|.*qwen4exp.cpp|llama-models.cpp)\.o:)' |cut -d: -f1)
printf '%s\n' "${targets[@]}"
ninja -C repo-build -j 4 "${targets[@]}"

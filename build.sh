#!/usr/bin/env bash
# Reproducible build for CPU MoE benchmarking on i7-9750H (AVX2)
set -euo pipefail
cd "$(dirname "$0")"

BUILD_DIR=${BUILD_DIR:-build}
CFLAGS_EXTRA=${CFLAGS_EXTRA:-}

cmake -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="$CFLAGS_EXTRA" \
  -DCMAKE_CXX_FLAGS="$CFLAGS_EXTRA" \
  -DGGML_NATIVE=ON \
  -DGGML_OPENMP=ON \
  -DGGML_BLAS=ON \
  -DGGML_CUDA=OFF \
  -DGGML_LTO=OFF \
  -DGGML_BUILD_TESTS=OFF \
  -DGGML_BUILD_EXAMPLES=OFF \
  -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF >/dev/null

cmake --build "$BUILD_DIR" --target llama-bench llama-cli llama-server -j 12

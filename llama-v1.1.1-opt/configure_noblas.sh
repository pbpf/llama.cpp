#!/bin/bash
set -euo pipefail
SRC=/home/benchmark/llama-v1.1.1-opt/llama.cpp-1.1.1
BUILD=/home/benchmark/llama-v1.1.1-opt/build-noblas
cmake -S "$SRC" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON \
  -DGGML_LTO=ON \
  -DGGML_CCACHE=ON \
  -DGGML_BLAS=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=OFF

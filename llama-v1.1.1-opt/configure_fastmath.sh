#!/bin/bash
set -euo pipefail
SRC=/home/benchmark/llama-v1.1.1-opt/llama.cpp-1.1.1
BUILD=/home/benchmark/llama-v1.1.1-opt/build-fastmath
cmake -S "$SRC" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG -ffast-math -funroll-loops" \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -ffast-math -funroll-loops" \
  -DGGML_NATIVE=ON \
  -DGGML_LTO=ON \
  -DGGML_CCACHE=ON \
  -DGGML_BLAS=ON \
  -DGGML_BLAS_VENDOR=OpenBLAS \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=OFF

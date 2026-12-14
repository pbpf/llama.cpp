#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cuda=/usr/local/cuda-13.0
build="$repo/build-sm75"
clean=(env -i "PATH=$cuda/bin:/usr/bin:/bin" "HOME=$HOME" LANG=C.UTF-8)

"${clean[@]}" cmake -S "$repo" -B "$build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$repo/install-sm75" \
  '-DCMAKE_IGNORE_PREFIX_PATH=/opt/llama;/opt/llama/lib;/opt/MATLAB/R2026b;/opt/MATLAB/R2026b/sys/cuda/glnxa64/cuda' \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
  -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON \
  '-DCMAKE_INSTALL_RPATH=$ORIGIN;$ORIGIN/../lib;/usr/local/cuda-13.0/lib64' \
  -DCMAKE_EXE_LINKER_FLAGS=-Wl,--disable-new-dtags \
  -DCMAKE_SHARED_LINKER_FLAGS=-Wl,--disable-new-dtags \
  -DCUDAToolkit_ROOT="$cuda" -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=75-real -DGGML_CUDA=ON -DGGML_NATIVE=ON \
  -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS -DGGML_BACKEND_DL=OFF \
  -DGGML_CUDA_NCCL=OFF -DGGML_CCACHE=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF

if rg -n '/opt/(llama/lib|MATLAB)' "$build/build.ninja"; then
  exit 1
fi

"${clean[@]}" cmake --build "$build" -j "${JOBS:-10}" \
  --target llama-server llama-cli llama-bench llama

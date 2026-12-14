#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/usr/local/cuda-13.0/bin:/usr/bin:/bin
unset LD_PRELOAD LD_LIBRARY_PATH LIBRARY_PATH CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH CUDA_HOME CUDA_PATH CUDAToolkit_ROOT CMAKE_PREFIX_PATH
cmake -S . -B examples-build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build examples-build -j 6

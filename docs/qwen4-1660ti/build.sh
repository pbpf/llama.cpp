#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
r=$PWD
which=$1
cuda=/usr/local/cuda-13.0
unset LD_LIBRARY_PATH LD_PRELOAD LD_AUDIT LIBRARY_PATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH CPATH CMAKE_PREFIX_PATH CUDA_HOME CUDA_PATH CUDAToolkit_ROOT CUDACXX CFLAGS CXXFLAGS LDFLAGS PKG_CONFIG_PATH CMAKE_MODULE_PATH
export PATH="$cuda/bin:/usr/bin:/bin"
export CCACHE_BASEDIR="$r/$which"
export CCACHE_NOHASHDIR=true
extra=()
if [[ $which = fusion ]]; then extra+=(-DGGML_CUDA_TU116_DP4A=ON -DGGML_CUDA_TU116_MMVQ=ON); fi
cmake -S "$which" -B "build-$which" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" -DCUDAToolkit_ROOT="$cuda" \
    -DCMAKE_CUDA_ARCHITECTURES=75-real -DGGML_CUDA=ON -DGGML_CUDA_NCCL=OFF \
    -DGGML_NATIVE=ON -DGGML_OPENMP=OFF -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON \
    -DCMAKE_INSTALL_RPATH="\$ORIGIN;\$ORIGIN/../lib;$cuda/lib64" \
    -DCMAKE_EXE_LINKER_FLAGS=-Wl,--disable-new-dtags \
    -DCMAKE_SHARED_LINKER_FLAGS=-Wl,--disable-new-dtags "${extra[@]}"
if grep -E '/opt/(llama/lib|MATLAB)' build-$which/{build.ninja,CMakeCache.txt}; then exit 2; fi
ninja -C build-$which -j"${2:-9}" llama-server
ldd build-$which/bin/llama-server | tee logs/$which.ldd
if grep -E 'not found|/opt/(llama/lib|MATLAB)' logs/$which.ldd;then exit 3;fi

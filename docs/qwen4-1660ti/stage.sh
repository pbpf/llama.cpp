#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
unset LD_LIBRARY_PATH LD_PRELOAD LD_AUDIT LIBRARY_PATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH CPATH CMAKE_PREFIX_PATH CUDA_HOME CUDA_PATH CUDAToolkit_ROOT CUDACXX CFLAGS CXXFLAGS LDFLAGS PKG_CONFIG_PATH CMAKE_MODULE_PATH
export PATH="/usr/local/cuda-13.0/bin:/usr/bin:/bin" CCACHE_BASEDIR="$PWD/fusion" CCACHE_NOHASHDIR=true
test -e tested-fusion/bin/llama-server || { mkdir -p tested-fusion; cp -a build-fusion/bin tested-fusion/; }
if grep -E '/opt/(llama/lib|MATLAB)' build-fusion/{build.ninja,CMakeCache.txt}; then exit 2; fi
ninja -C build-fusion -j8 all >logs/ninja-all.log 2>&1 || { tail -25 logs/ninja-all.log;exit 1; }
sha256sum -c build.sha256
cmake --install build-fusion --prefix "$PWD/stage" >logs/stage-install.log
g++ -std=c++17 -O3 -DNDEBUG -march=native -pthread -Ifusion/ggml/include -Ifusion/ggml/src fusion/tests/test-backend-ops.cpp \
 -L"$PWD/build-fusion/bin" -Wl,--disable-new-dtags,-rpath,'$ORIGIN:$ORIGIN/../lib:/usr/local/cuda-13.0/lib64' -lggml -lggml-base -lggml-cpu -o stage/bin/test-backend-ops

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PKG_CONFIG_PATH=/opt/llama/lib/pkgconfig
pkg-config --cflags --libs llama
c++ main.cpp -o pkgcheck -Wl,-rpath,/opt/llama/lib $(pkg-config --cflags --libs llama)
./pkgcheck
cmake -S . -B out -G Ninja -DCMAKE_PREFIX_PATH=/opt/llama -DCUDAToolkit_ROOT=/usr/local/cuda-13.0
cmake --build out
./out/linkcheck

#!/bin/bash
set -eu
lib=/home/benchmark/.local/opt/llama.cpp/7de1119-tg-k-scales/lib
g++ -std=c++20 -march=native -O3 -pthread -I ../llama-cuda-perf/source/ggml/include replay.cpp -L "$lib" -Wl,-rpath,"$lib" -Wl,--disable-new-dtags -lggml-cpu -lggml-base -o replay-llama
g++ -std=c++20 -march=native -O3 -pthread -DBASALT -DBASALT_CUDA_CC=120 -I upstream/include replay.cpp -L cpu-diag -lkernels_cpu -lplatform -lggml_quants -ldl -o replay-basalt
ldd replay-llama
ldd replay-basalt

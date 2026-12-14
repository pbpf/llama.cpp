#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
build="$root/build"
target=bin/libggml-cpu.so.1.2.0
clean=(env -i PATH=/usr/local/cuda-13.0/bin:/usr/bin:/bin LANG=C.UTF-8 HOME=/home/benchmark)
"${clean[@]}" ninja -C "$build" -j2 ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/ggml-cpu.c.o
cd "$build"
link=$(ninja -t commands "$target" | tail -1)
"${clean[@]}" /bin/bash -c "$link"
mkdir -p "$root/candidate-cpu"
cp -an "$root/candidate-skip/." "$root/candidate-cpu/"
cp -- "$build/$target" "$root/candidate-cpu/lib/libggml-cpu.so.1.2.0"
env -u LD_PRELOAD -u LD_AUDIT LD_LIBRARY_PATH=/opt/llama/lib:/opt/MATLAB/R2026b/sys/cuda/glnxa64/cuda/lib64 \
    ldd "$root/candidate-cpu/bin/llama-server"

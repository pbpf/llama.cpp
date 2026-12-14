#!/bin/bash
set -euo pipefail
study=$(cd -- "$(dirname -- "$0")" && pwd -P)
model=/opt/llama/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
cd "$study"
env -i PATH=/usr/bin:/bin LANG=C.UTF-8 /usr/bin/g++ -O3 -march=native -std=c++20 \
  -I ../source/ggml/include model-rows.cpp -L ../tg-k-scales/lib -Wl,-rpath,'$ORIGIN/../tg-k-scales/lib' \
  -Wl,--disable-new-dtags -lggml-cpu -lggml-base -pthread -o model-rows
for matrix in '2641560672 2048 q4' '359859296 2048 iq4' '12842108000 512 q5' '18747688032 512 q6'; do
  read -r offset width type <<< "$matrix"
  env -i PATH=/usr/bin:/bin LANG=C.UTF-8 ./model-rows "$model" "$offset" "$width" "$type"
done

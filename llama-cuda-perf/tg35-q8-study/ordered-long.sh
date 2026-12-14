#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
binary="$root/tg35-direct-overlap/bin/llama-server"
flags=(--no-spec --q8-rows 8 --skip-gpu-misses --compact-cpu-ids --fuse-cpu-experts --expert-threads 6 --prefetch-expert-rows 8 --overlap-shared --register-host --n-predict 192 --cases long16384)
for run in A B; do
  options=()
  [[ "$run" = B ]] && options=(--ordered-cache-copy)
  timeout --signal=TERM --kill-after=12s 145s python3 "$root/results/benchmark.py" "tg35-ordered-long-$run" "$binary" "${flags[@]}" "${options[@]}"
done

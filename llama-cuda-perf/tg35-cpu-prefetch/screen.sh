#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
binary="$root/tg35-cpu-rows/bin/llama-server"
flags=(--no-spec --q8-rows 8 --skip-gpu-misses --compact-cpu-ids --fuse-cpu-experts --expert-threads 6 --prefetch-expert-rows 8 --overlap-shared --register-host --n-predict 192 --cases copy original sampling)
if [[ "${1:-}" == --ordered ]]; then flags+=(--ordered-cache-copy); fi
for entry in A1:0 PF:1 ROW:2 A2:0; do
  timeout --signal=TERM --kill-after=12s 115s python3 "$root/results/benchmark.py" \
    "tg35-cpu-rows-${entry%:*}" "$binary" "${flags[@]}" --expert-row-tuning "${entry#*:}"
done

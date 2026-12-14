#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
binary="$root/tg-k-scales/bin/llama-server"
flags=(--no-spec --q8-rows 8 --skip-gpu-misses --compact-cpu-ids --fuse-cpu-experts --expert-threads 6 --prefetch-expert-rows 8 --overlap-shared --cases copy original sampling --n-predict 192)
for case in A1 B1 B2 A2; do
  extra='[]'
  if [[ "$case" = B* ]]; then
    extra='["--threads","6","--cpu-mask","3f","--cpu-strict","1","--threads-batch","8","--cpu-mask-batch","fff","--cpu-strict-batch","0"]'
  fi
  python3 "$root/results/benchmark.py" "tg35-affinity-$case" "$binary" "${flags[@]}" --extra "$extra"
done

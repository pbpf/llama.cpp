#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
binary="$root/tg35-direct-overlap/bin/llama-server"
flags=(--no-spec --q8-rows 8 --skip-gpu-misses --compact-cpu-ids --fuse-cpu-experts --expert-threads 6 --prefetch-expert-rows 8 --overlap-shared --register-host --n-predict 192 --cases copy original sampling)
for case in A1 ORD STAGE A2; do
  options=()
  case "$case" in
    ORD) options=(--ordered-cache-copy) ;;
    STAGE) options=(--ordered-cache-copy --stage-expert-output) ;;
  esac
  timeout --signal=TERM --kill-after=10s 115s python3 "$root/results/benchmark.py" "tg35-pinned-scheduler-$case" "$binary" "${flags[@]}" "${options[@]}"
done

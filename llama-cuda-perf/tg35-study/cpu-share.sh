#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
binary="$root/tg-k-scales/bin/llama-server"
flags=(--no-spec --q8-rows 8 --skip-gpu-misses --compact-cpu-ids --fuse-cpu-experts --expert-threads 6 --prefetch-expert-rows 8 --overlap-shared --register-host --n-predict 192 --cases copy original sampling)
for key in baseline1 share80 share85 share95 baseline2; do
  case "$key" in
    baseline*) share=0.9 ;;
    share80) share=0.8 ;;
    share85) share=0.85 ;;
    share95) share=0.95 ;;
  esac
  timeout --signal=TERM --kill-after=12s 100s python3 "$root/results/benchmark.py" "tg35-share-$key" "$binary" "${flags[@]}" --cpu-share "$share"
done

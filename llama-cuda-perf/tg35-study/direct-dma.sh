#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
binary="$root/tg-k-scales/bin/llama-server"
flags=(--no-spec --q8-rows 8 --skip-gpu-misses --compact-cpu-ids --fuse-cpu-experts --expert-threads 6 --prefetch-expert-rows 8 --overlap-shared --cases copy original sampling --n-predict 192)
awk '/^MemAvailable:/ { exit !($2 > 29360128) }' /proc/meminfo
run() {
  timeout --signal=TERM --kill-after=12s 100s python3 "$root/results/benchmark.py" "tg35-dma-$1" "$binary" "${flags[@]}" "${@:2}"
}
if [[ "${1:-}" != --resume-after-b1 ]]; then
  run B1 --register-host
fi
run A1
run A2
run B2 --register-host

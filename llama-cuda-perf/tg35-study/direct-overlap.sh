#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
base="$root/tg-k-scales/bin/llama-server"
candidate="$root/tg35-direct-overlap/bin/llama-server"
flags=(--no-spec --q8-rows 8 --skip-gpu-misses --compact-cpu-ids --fuse-cpu-experts --expert-threads 6 --prefetch-expert-rows 8 --overlap-shared --n-predict 192 --register-host)
awk '/^MemAvailable:/ { exit !($2 > 29360128) }' /proc/meminfo
run() {
  local label=$1 binary=$2
  shift 2
  timeout --signal=TERM --kill-after=12s 155s python3 "$root/results/benchmark.py" "tg35-direct-$label" "$binary" "${flags[@]}" "$@"
}
case "${1:-}" in
  --long)
    run L-dma "$base" --cases long16384
    ;;
  *)
    run C1 "$candidate" --cases copy original sampling --pin-decode
    run B1 "$candidate" --cases copy original sampling --pin-decode --early-moe-cpu
    run B2 "$candidate" --cases copy original sampling --pin-decode --early-moe-cpu
    run C2 "$candidate" --cases copy original sampling --pin-decode
    ;;
esac

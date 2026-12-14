#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
inventory="$root/tg35-q8/bin/llama-server"
flags=(--no-spec --q8-rows 8 --skip-gpu-misses --compact-cpu-ids --fuse-cpu-experts --expert-threads 6 --prefetch-expert-rows 8 --overlap-shared --register-host --n-predict 192)
if [[ "${1:-}" == --long ]]; then
  for run in "L-A1:0" "L-B1:$2" "L-B2:$2" "L-A2:0"; do
    timeout --signal=TERM --kill-after=10s 145s python3 "$root/results/benchmark.py" "tg35-q8-${run%:*}" "$inventory" "${flags[@]}" --q8-reuse "${run#*:}" --cases long16384
  done
else
  for run in A1:0 P4:4 P8:8 AL:1 A2:0; do
    timeout --signal=TERM --kill-after=10s 115s python3 "$root/results/benchmark.py" "tg35-q8-${run%:*}" "$inventory" "${flags[@]}" --q8-reuse "${run#*:}" --cases copy original sampling
  done
fi

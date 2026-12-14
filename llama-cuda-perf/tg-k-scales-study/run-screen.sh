#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
cases=("${@:-}")
if [[ -z "${cases[0]}" ]]; then cases=(copy original sampling); fi
flags=(--no-spec --q8-rows 8 --skip-gpu-misses --compact-cpu-ids --fuse-cpu-experts --expert-threads 6 --prefetch-expert-rows 8 --overlap-shared --cases "${cases[@]}" --n-predict 192)
run() {
  python3 "$root/results/benchmark.py" "tg-k-scales-$1" "$root/$2/bin/llama-server" "${flags[@]}"
}
if [[ "${cases[0]}" = long16384 ]]; then
  run L-A tg-shared
  run L-B tg-k-scales
else
  run A1 tg-iq4-control
  run B1 tg-k-scales
  run B2 tg-k-scales
  run A2 tg-iq4-control
fi

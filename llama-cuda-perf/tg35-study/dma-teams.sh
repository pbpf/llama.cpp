#!/bin/bash
set -euo pipefail
lab=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
binary="$lab/tg-k-scales/bin/llama-server"
flags=(--no-spec --q8-rows 8 --skip-gpu-misses --compact-cpu-ids
       --fuse-cpu-experts --prefetch-expert-rows 8 --overlap-shared
       --register-host --n-predict 192 --cases copy original sampling)
for entry in A1:6 B4:4 B8:8 A2:6; do
    timeout --signal=TERM --kill-after=12s 110s python3 "$lab/results/benchmark.py" \
        "tg35-dma-teams-${entry%:*}" "$binary" "${flags[@]}" --expert-threads "${entry#*:}"
done

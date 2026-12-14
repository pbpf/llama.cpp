#!/bin/bash
set -euo pipefail
study=$(cd -- "$(dirname -- "$0")" && pwd -P)
lab=$(dirname -- "$study")
wait_seconds=${1:-0}
source_flags=(--no-spec --q8-rows 8 --skip-gpu-misses --compact-cpu-ids
              --fuse-cpu-experts --prefetch-expert-rows 8 --overlap-shared
              --register-host --expert-threads 8 --n-predict 192)

idle() {
    local memory
    memory=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) || return 1
    [[ "$memory" =~ ^[0-9]+$ && "$memory" -le 300 ]] || return 1
    curl --noproxy '*' -fsS --max-time 4 http://127.0.0.1:8081/v1/models |
        python3 -c 'import json,sys; p=json.load(sys.stdin)["data"]; sys.exit(not p or any(m["status"]["value"]!="unloaded" for m in p))'
}

deadline=$((SECONDS + wait_seconds))
until idle; do
    if (( SECONDS >= deadline )); then
        printf 'Independent tests deferred because the GPU is in use.\n'
        exit 75
    fi
    sleep 5
done

for variant in tg-k-scales tg35-indexer; do
    timeout 15s env -i PATH=/usr/bin:/bin LANG=C.UTF-8 "$study/check-$variant" |
        tee "$study/micro-$variant.txt"
done

run() {
    local label=$1 variant=$2
    shift 2
    timeout --signal=TERM --kill-after=12s 145s python3 "$lab/results/benchmark.py" \
        "tg35-indexer-$label" "$lab/$variant/bin/llama-server" "${source_flags[@]}" "$@"
}

run A1 tg-k-scales --cases copy original sampling
run graph tg-k-scales --cuda-graph-opt --cases copy original sampling
run rows tg35-indexer --cases copy original sampling
run A2 tg-k-scales --cases copy original sampling
run long-A tg-k-scales --cases long16384
run long-B tg35-indexer --cases long16384

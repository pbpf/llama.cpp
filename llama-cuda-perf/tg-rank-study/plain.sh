#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
runs=(plain-B1 plain-A1 plain-A2 plain-B2)
for run in "${runs[@]}"; do test ! -e "$run.log"; done
unset TG_TAPE TG_POLICY TG_STATS TG_FIXED_INPUT LLAMA_MOE_CACHE_ADAPTIVE
python3 -Bu runtime.py "${runs[@]}" > plain-observe.log &
observe=$!
sed -e 's/fixed-B2.input/plain.done/' -e 's/thermals.done/plain.done/' temperatures.py > plain-temperatures.py
python3 -Bu plain-temperatures.py > plain-temperatures.txt &
watch=$!
trap 'kill "$observe" "$watch" 2>/dev/null || true' EXIT
for job in "${runs[@]}"; do
    if [[ "$job" == plain-A* ]]; then
        variant=tg-k-scales
        unset LLAMA_MOE_CACHE_ADAPTIVE
    else
        variant=tg-adaptive-rank
        export LLAMA_MOE_CACHE_ADAPTIVE=1
    fi
    echo "$job $(date -Iseconds)"
    cat /sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count > "$job.thermal"
    bash bench.sh "$job" "$variant" --cases copy original sampling long16384 | tee "$job.log"
    cat /sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count >> "$job.thermal"
done
touch plain.done
wait "$observe"
wait "$watch"
python3 -B plain.py

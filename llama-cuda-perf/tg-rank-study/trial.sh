#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export TG_TAPE=1
unset TG_POLICY TG_STATS TG_FIXED_INPUT LLAMA_MOE_CACHE_ADAPTIVE
for job in "$@"; do
    side=${job#*-}
    side=${side:0:1}
    unset TG_FIXED_INPUT LLAMA_MOE_CACHE_ADAPTIVE
    if [[ "$job" == fixed-* ]]; then
        export TG_FIXED_INPUT="$PWD/record-A.tokens"
        test "$(stat -c %s "$TG_FIXED_INPUT")" -eq 3136
    fi
    case "$side" in
      A) variant=tg-k-scales ;;
      B) variant=tg-adaptive-rank
         export LLAMA_MOE_CACHE_ADAPTIVE=1 ;;
      *) exit 2 ;;
    esac
    test ! -e "$job.log"
    echo "$job $(date -Iseconds)"
    cat /sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count > "$job.thermal"
    bash bench.sh "$job" "$variant" --route-trace --cases copy original sampling long16384 | tee "$job.log"
    cat /sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count >> "$job.thermal"
    test "$(stat -c %s "$job.tokens")" -eq 3136
    test "$(stat -c %s "$job.tokens.times")" -eq 6272
    python3 -B traces.py "$job.routes" "$job.input"
    python3 -B analysis.py "$job"
done

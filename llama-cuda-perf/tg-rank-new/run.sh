#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
unset TG_TAPE TG_FIXED_INPUT TG_POLICY TG_STATS LLAMA_MOE_CACHE_ADAPTIVE
for label in "$@"; do
    name=${label%-*}
    arm=${label#*-}
    unset LLAMA_MOE_CACHE_ADAPTIVE
    case "${arm:0:1}" in
    A) pkg=tg-k-scales ;;
    B) pkg=tg-adaptive-rank; export LLAMA_MOE_CACHE_ADAPTIVE=1 ;;
    C) pkg=tg-adaptive-pair; export LLAMA_MOE_CACHE_ADAPTIVE=1 ;;
    *) exit 4 ;;
    esac
    test ! -e "$label.log"
    args=()
    cases=(copy original sampling long16384)
    case "$name" in
        core) args=(--route-trace) ;;
        clean) ;;
        screen|twin|check|repeat)
          args=(--extra '["--batch-size","512","--ubatch-size","64","--spec-draft-type-k","q4_0","--spec-draft-type-v","q4_0","--spec-draft-n-ubatch","8","-lv","4"]' --route-trace)
          if [[ "$name" != check ]]; then args+=(--mtp 1); fi
          if [[ "$name" == screen || "$name" == check ]]; then cases=(copy original sampling); fi ;;
        *) exit 5 ;;
    esac
    echo "$label $(date -Iseconds)"
    cat /sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count > "$label.thermal"
    bash bench.sh "$label" "$pkg" "${args[@]}" --cases "${cases[@]}" | tee "$label.log"
    cat /sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count >> "$label.thermal"
done

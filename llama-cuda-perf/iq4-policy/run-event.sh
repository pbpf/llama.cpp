#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>bench.lock
flock -n 9
ulimit -c 0
export LLAMA_MOE_CACHE_ADAPTIVE=1
unset TG_TAPE TG_FIXED_INPUT TG_STATS TG_POLICY
label=$1
case "$label" in
 trace*|probe*) export TG_TAPE=1 ;;
 fixed*) export TG_FIXED_INPUT="$PWD/trace-896-32-base.tokens" ;;
esac
test ! -e "$label.log"
date -Iseconds > "$label.start"
cat /sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_{count,total_time_ms} >"$label.thermal"
trap 'cat /sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_{count,total_time_ms} >>"$label.thermal"' EXIT
bash bench-event.sh "$@" 2>&1 |tee "$label.log"

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
start_log=$(ls -t -- *.before |head -1)
for i in {1..480};do test -f "${start_log%.before}.after" && break; sleep 1;done
test -f "${start_log%.before}.after"
cmp "${start_log%.before}.after" initial.snapshot
python3 -Bu fused.py --ptx >compile-fused.log 2>&1
printf '%s\n' six2-1280-32-guard six1-1280-32-fused six1-1280-32-ptx six2-1280-32-fused >fused.txt
bash teams.sh --allow-idle-unload fused.txt

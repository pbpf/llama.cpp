#!/bin/bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
umask 077
nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader,nounits --loop-ms=200 > production.gpu.log &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
python3 -Bu verify.py 2>&1 |tee smoke.log

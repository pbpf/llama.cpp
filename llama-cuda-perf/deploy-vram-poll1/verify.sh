#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
nvidia-smi --query-gpu=memory.used,clocks.sm,clocks.mem,temperature.gpu --format=csv,noheader,nounits -lms 200 >production.gpu.log &
smi=$!
trap 'kill "$smi" 2>/dev/null || true' EXIT
python3 -Bu verify.py 2>&1|tee verify.log

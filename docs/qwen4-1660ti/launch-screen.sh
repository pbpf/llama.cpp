#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
while test -e /proc/152304/comm && grep -qx ninja /proc/152304/comm; do sleep 5; done
if ! test -x build-fusion/bin/llama-server || ! test -s logs/fusion.ldd || grep -Eq 'not found|/opt/(llama/lib|MATLAB)' logs/fusion.ldd; then tail -8 logs/fusion3.build; exit 1; fi
git -C stock diff --quiet HEAD
git -C fusion diff --quiet HEAD
sleep 18
test ! -e logs/STOP
python3 -Bu bench/ab.py     plain:F:LLAMA_MOE_BORROW_MAX_TOKENS=0     cap8:F:LLAMA_MOE_BORROW_MAX_TOKENS=8     cap1:F:LLAMA_MOE_BORROW_MAX_TOKENS=1     cap4:F:LLAMA_MOE_BORROW_MAX_TOKENS=4     packed:F:LLAMA_MOE_BORROW_MAX_TOKENS=1:LLAMA_MOE_PACK_RUNS=24     |& tee logs/screen.log

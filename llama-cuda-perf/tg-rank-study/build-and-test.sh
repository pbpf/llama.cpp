#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/usr/local/cuda-13.0/bin:/usr/bin:/bin
unset LD_LIBRARY_PATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH CPATH LIBRARY_PATH
python3 -B make-policy.py "$1"
python3 -B build.py tg-adaptive-rank llama-moe-cache.cpp > build-final.log 2>&1
g++ -std=c++17 -O3 -march=native -DACTUAL sim.cpp -o replay
g++ -std=c++17 -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer check-policy.cpp -o check-policy
./check-policy > checks.txt
printf '0 0 0 0 0 0 0\n1 0 0 0 0 0 0\n' > modes
./replay separate.bin check < modes > separate.final 2> separate.audit
./replay series.bin check < modes > series.final 2> series.audit
git -C reference apply --check "$PWD/adaptive.patch"
cat checks.txt build-final.log

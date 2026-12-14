#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/usr/local/cuda-13.0/bin:/usr/bin:/bin
unset LD_LIBRARY_PATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH CPATH LIBRARY_PATH
python3 -B make-pair.py
git -C reference apply --check "$PWD/adaptive.patch"
python3 -B build.py tg-adaptive-pair llama-moe-cache.cpp > build-final.log 2>&1
g++ -std=c++17 -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer verify-pair.cpp -o verify-pair
./verify-pair > checks.txt
g++ -std=c++17 -O3 -march=native verify-pair.cpp -o replay
cat checks.txt build-final.log
g++ -std=c++17 -O3 -march=native verify-rank.cpp -o replay-rank

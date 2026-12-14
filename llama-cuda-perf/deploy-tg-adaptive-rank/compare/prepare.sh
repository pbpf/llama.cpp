#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
base=../../tg-rank-new
sed -e 's|#include "../tg-rank-study/|#include "../../tg-rank-study/|' -e 's/(g==1 ? 277:86)/(g==1 ? atoi(argv[3]):atoi(argv[4]))/' "$base/verify-rank.cpp" > slots.cpp
env -i PATH=/usr/bin:/bin HOME="$HOME" /usr/bin/g++ -std=c++17 -O3 -march=native slots.cpp -o slots
for x in core-B3 core-B4; do
    for ext in routes server.log decisions.tsv; do ln -sfn "$base/$x.$ext" "$x.$ext"; done
done
for ext in routes server.log; do ln -sfn "../retry/trace-B832.$ext" "trace-B832.$ext"; done

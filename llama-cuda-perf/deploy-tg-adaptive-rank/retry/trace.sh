#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
export LLAMA_MOE_CACHE_ADAPTIVE=1
bash bench.sh "$1" "$HOME/.local/opt/llama.cpp/7de1119-tg-adaptive-rank" --route-trace --cases copy original sampling long16384

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
export LLAMA_MOE_CACHE_ADAPTIVE=1
label=$1; shift; bash bench.sh "$label" "$HOME/.local/opt/llama.cpp/7de1119-tg-adaptive-rank" --extra '["-lv","4"]' --cases copy original sampling "$@"

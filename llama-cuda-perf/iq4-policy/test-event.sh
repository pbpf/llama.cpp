#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
label=$1
IFS=- read -r group budget prefetch rep <<<"$label"
[[ "$group" =~ ^[a-z0-9]+$ && "$rep" =~ ^[a-z0-9]+$ && "$budget" =~ ^[0-9]+$ && "$prefetch" =~ ^[0-9]+$ ]]
(( budget>=896 && budget<=1324 && prefetch>=16 && prefetch<=64 && budget+prefetch<=1356 ))
export PRIVATE_FIRST_SHARD=/opt/llama/lib/llama.cpp/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
export GGML_COMPACT_INDEXER=1 LLAMA_MOE_PREFETCH_MIB="$prefetch"
flags=()
case "$group" in trace*|probe*) flags+=(--route-trace) ;; esac
exec bash run-event.sh "$label" "$rep" "${flags[@]}" --cache-budget "$budget" --extra '["-lv","4","--poll","1","--threads-batch","8","--poll-batch","1","--jinja","--reasoning","on"]' --cases copy original sampling long16384

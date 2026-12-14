#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
label=$1
case "$label" in
  iq*) export PRIVATE_FIRST_SHARD=/home/benchmark/Download/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf ;;
  qk*) unset PRIVATE_FIRST_SHARD ;;
  *) exit 2 ;;
esac
export GGML_COMPACT_INDEXER=1 LLAMA_MOE_PREFETCH_MIB=32
exec bash run.sh "$label" installed --extra '["-lv","4","--poll","1","--threads-batch","8","--poll-batch","1"]' --cases copy original sampling long16384

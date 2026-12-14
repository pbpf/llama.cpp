#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
label=$1
pkg=$2
weight=$3
shift 3
case "$weight" in
  old) export PRIVATE_FIRST_SHARD=$(readlink -f ../deploy-tg-adaptive-rank/backup/models/*-00001-of-00002.gguf);;
  new) unset PRIVATE_FIRST_SHARD ;;
  *) exit 2;;
esac
export GGML_COMPACT_INDEXER=1
bash run.sh "$label" "tg-vram-$pkg" --extra '["-lv","4"]' --cases copy original sampling long16384 "$@"

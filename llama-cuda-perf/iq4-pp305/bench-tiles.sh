#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
label=$1
variant=$2
shift 2
extra=()
for key in VRAM_SPIN LLAMA_MOE_PREFETCH_MIB PRIVATE_FIRST_SHARD TG_TAPE TG_FIXED_INPUT TG_POLICY TG_STATS LLAMA_MOE_CACHE_ADAPTIVE LLAMA_VRAM_DIAG LLAMA_VRAM_TEST GGML_CUDA_POOL_DEBUG GGML_COMPACT_INDEXER; do
  if [[ -v "$key" ]]; then extra+=("$key=${!key}"); fi
done
case "${label%%-*}" in
 six*|finalsix*|fixedsix*|probesix*) team=6 ;;
 seven*|finalseven*|fixedseven*|probeseven*) team=7 ;;
 nine*|finalnine*|fixednine*|probenine*) team=9 ;;
 ten*|finalten*|fixedten*|probeten*) team=10 ;;
 eleven*|finaleleven*|fixedeleven*|probeeleven*) team=11 ;;
 twelve*|finaltwelve*|fixedtwelve*|probetwelve*) team=12 ;;
 *) team=8 ;;
esac
env -i "${extra[@]}" HOME=/home/benchmark LANG=C.UTF-8 PATH=/usr/local/bin:/usr/local/cuda-13.0/bin:/usr/bin:/bin \
 python3 -Bu bench-tiles.py "$label" "$PWD/$variant/bin/llama-server" --no-spec --q8-rows 8 --skip-gpu-misses --compact-cpu-ids --fuse-cpu-experts --expert-threads "$team" --prefetch-expert-rows 8 --overlap-shared --register-host --n-predict 192 "$@"

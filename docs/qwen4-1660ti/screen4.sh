#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
base=F:LLAMA_MOE_BORROW_MAX_TOKENS=1:LLAMA_MOE_PACK_RUNS=24:QWEN4_PP_GROUP=2:LLAMA_MOE_BORROW_LAYERS=4:LLAMA_MOE_CACHE_PINNED_DECODE=1
python3 -Bu bench/ab.py     combo:$base:GGML_LAB_POLL_BATCH=0     pf4:$base:GGML_CPU_EXPERT_PREFETCH_ROWS=4     pf12:$base:GGML_CPU_EXPERT_PREFETCH_ROWS=12     widepin:${base/LAYERS=4/LAYERS=10} \
    pinagain:$base     |& tee logs/screen4.log

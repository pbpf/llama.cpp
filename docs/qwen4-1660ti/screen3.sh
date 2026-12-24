#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
base=F:LLAMA_MOE_BORROW_MAX_TOKENS=1:LLAMA_MOE_PACK_RUNS=24:QWEN4_PP_GROUP=2
light=$base:LLAMA_MOE_BORROW_LAYERS=4
python3 -Bu bench/ab.py     pinned:$light:LLAMA_MOE_CACHE_PINNED_DECODE=1     chill:$light:GGML_LAB_POLL_BATCH=0     cold:F:LLAMA_MOE_BORROW_MAX_TOKENS=0:LLAMA_MOE_PACK_RUNS=24:QWEN4_PP_GROUP=2     spread:$base:LLAMA_MOE_BORROW_LAYERS=10     |& tee logs/screen3.log

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
common=F:LLAMA_MOE_BORROW_MAX_TOKENS=1:LLAMA_MOE_PACK_RUNS=24
python3 -Bu bench/ab.py    group2:$common:QWEN4_PP_GROUP=2    pin2:$common:QWEN4_PP_GROUP=2:GGML_LAB_PIN_CORES=1    oldorder:$common:QWEN4_PP_GROUP=2:GGML_CUDA_MOE_EXPERT_ORDER=0    fewer:$common:QWEN4_PP_GROUP=2:LLAMA_MOE_BORROW_LAYERS=4    group1:$common:QWEN4_PP_GROUP=1    |& tee logs/screen2.log

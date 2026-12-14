#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export LLAMA_MOE_PREFETCH_MIB=32
for label in "$@";do
    weight=new
    if [[ $label == *old* ]];then weight=old; fi
    opts=()
    if [[ $label == *pin* ]];then opts+=(--pin-decode); fi
    date -Iseconds
    python3 -Bu observe.py "$label" stream "$weight" "${opts[@]}"
    python3 -B compare.py "$label"
done

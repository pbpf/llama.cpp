#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export LLAMA_MOE_PREFETCH_MIB=32
for label in "$@"; do
    weight=new
    if [[ $label == *old* ]];then weight=old; fi
    unset VRAM_SPIN
    if [[ $label =~ ^spin([0-9]+)k ]]; then
        export VRAM_SPIN=$((1000 * ${BASH_REMATCH[1]}))
    fi
    opts=()
    if [[ $label =~ batch([0-9]+) ]]; then
        opts+=(--extra "[\"-lv\",\"4\",\"--threads-batch\",\"${BASH_REMATCH[1]}\"]")
    fi
    if [[ $label =~ ^poll([0-9]+) ]]; then
        poll=${BASH_REMATCH[1]}
        opts+=(--extra "[\"-lv\",\"4\",\"--poll\",\"$poll\",\"--threads-batch\",\"8\",\"--poll-batch\",\"$poll\"]")
    fi
    date -Iseconds
    test ! -e "$label.monitor"
    python3 -B cpu-check.py "$label" >"$label.cpu" &
    cpu=$!
    trap 'kill "$cpu" 2>/dev/null || true' EXIT
    python3 -Bu observe.py "$label" stream "$weight" "${opts[@]}"
    wait "$cpu"
    trap - EXIT
    python3 -B compare.py "$label"
done

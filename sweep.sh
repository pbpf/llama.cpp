#!/usr/bin/env bash
# Quick tg sweep: $1 = label, rest = env assignments
cd /home/connor/Download/llama-111
BIN=${BIN:-./build-cuda/bin/llama-bench}
M=/opt/llama/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
run() {
  env "$@" $BIN -m $M -p 512 -n 128 -t ${THREADS:-8} -r ${REPS:-4} \
    -ngl 99 -ncmoe 99 -fa on -ctk q8_0 -ctv q8_0 ${EXTRA:-} 2>/dev/null \
    | awk -F'|' '/tg128/{split($(NF-1),a,"±");gsub(/ /,"",a[1]);print a[1]}'
}
lbl=$1; shift
a=$(run "$@"); b=$(run "$@")
echo "$lbl tg=$a,$b"

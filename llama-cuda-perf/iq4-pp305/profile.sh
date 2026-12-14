#!/usr/bin/env bash
set -euo pipefail

results=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
root=$(dirname -- "$results")
binary=$(realpath -- "$1")
label=$2
case_name=$3
shift 3
nsys=$(find "$root/tools/nsight" -type f -name nsys -executable -print -quit)
test -x "$nsys"
mkdir -p "$root/tools"/{nsys-home,nsys-tmp,nsys-config}
clean=(env -i PATH=/usr/local/cuda-13.0/bin:/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8
    "HOME=$root/tools/nsys-home" "TMPDIR=$root/tools/nsys-tmp" "XDG_CONFIG_HOME=$root/tools/nsys-config")
stem="$results/$label"

"${clean[@]}" "$nsys" profile --trace=cuda,nvtx --cuda-graph-trace=node \
  --sample=none --cpuctxsw=none --force-overwrite=true -o "$stem" \
  /usr/bin/python3 "$results/capture.py" "$binary" "$label" --case "$case_name" "$@"
test -s "$stem.json"
"${clean[@]}" "$nsys" export --type=sqlite --force-overwrite=true -o "$stem.sqlite" "$stem.nsys-rep"
python3 "$root/results/summarize-trace.py" "$stem.sqlite" | tee "$stem.summary.txt"

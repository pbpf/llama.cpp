#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
baseline_objects=/home/benchmark/Download/llama-upstream-20261210/build-sm75
build="$root/build"
cuda_variant="$root/${1:-candidate}"
output="$root/${2:-candidate-moe}"
target=bin/libllama.so.1.1.1
clean=(env -i PATH=/usr/local/cuda-13.0/bin:/usr/bin:/bin LANG=C.UTF-8 HOME=/home/benchmark)
test "$(git -C "$root/source" rev-parse HEAD)" = "$(git -C "$baseline_objects/.." rev-parse HEAD)"
cmp -- "$baseline_objects/$target" "$root/baseline/lib/libllama.so.1.1.1"

extra_targets=()
if (( $# > 2 )); then
    extra_targets=("${@:3}")
fi
"${clean[@]}" ninja -C "$build" -j2 src/CMakeFiles/llama.dir/llama-moe-cache.cpp.o "${extra_targets[@]}"
cd "$build"
link=$(ninja -t commands "$target" | tail -1)
ROOT_OBJECTS="$baseline_objects" LINK_COMMAND="$link" python3 - <<'PY'
import os
from pathlib import Path
import shlex
import shutil

source = Path(os.environ["ROOT_OBJECTS"])
for word in shlex.split(os.environ["LINK_COMMAND"]):
    if word.startswith("src/CMakeFiles/llama.dir/") and word.endswith(".cpp.o"):
        dst = Path(word)
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / dst, dst)
PY
"${clean[@]}" /bin/bash -c "$link"
mkdir -p "$output"
cp -an "$cuda_variant/." "$output/"
cp -- "$cuda_variant/lib/libggml-cuda.so.1.2.0" "$output/lib/libggml-cuda.so.1.2.0"
cp -- "$build/$target" "$output/lib/libllama.so.1.1.1"
"${clean[@]}" ldd "$output/bin/llama-server"

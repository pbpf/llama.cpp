#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
baseline_objects=/home/benchmark/Download/llama-upstream-20261210/build-sm75
build="$root/build"
input="$root/${1:?input package}"
output="$root/${2:?output package}"
target=bin/libggml-base.so.1.2.0
clean=(env -i PATH=/usr/local/cuda-13.0/bin:/usr/bin:/bin LANG=C.UTF-8 HOME=/home/benchmark)
test "$(git -C "$root/source" rev-parse HEAD)" = "$(git -C "$baseline_objects/.." rev-parse HEAD)"
cmp -- "$baseline_objects/$target" "$root/baseline/lib/libggml-base.so.1.2.0"

"${clean[@]}" ninja -C "$build" -j2 ggml/src/CMakeFiles/ggml-base.dir/ggml-backend.cpp.o
cd "$build"
link=$(ninja -t commands "$target" | tail -1)
ROOT_OBJECTS="$baseline_objects" LINK_COMMAND="$link" python3 - <<'PY'
import os
from pathlib import Path
import shlex
import shutil

source = Path(os.environ['ROOT_OBJECTS'])
for word in shlex.split(os.environ['LINK_COMMAND']):
    if word.startswith('ggml/src/CMakeFiles/ggml-base.dir/') and word.endswith('.o'):
        dst = Path(word)
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / dst, dst)
PY
"${clean[@]}" /bin/bash -c "$link"
mkdir -p "$output"
cp -an "$input/." "$output/"
cp -- "$build/$target" "$output/lib/libggml-base.so.1.2.0"
"${clean[@]}" ldd "$output/bin/llama-server"

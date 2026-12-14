#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
baseline_objects=/home/benchmark/Download/llama-upstream-20261210/build-sm75
candidate="$root/${1:-candidate}"
build="$root/build"
cuda_subdir=ggml/src/ggml-cuda
object_dir="$cuda_subdir/CMakeFiles/ggml-cuda.dir"
target=bin/libggml-cuda.so.1.2.0
clean=(env -i PATH=/usr/local/cuda-13.0/bin:/usr/bin:/bin LANG=C.UTF-8 HOME=/home/benchmark)
baseline_sha=$(git -C "$baseline_objects/.." rev-parse HEAD)
test "$baseline_sha" = "$(git -C "$root/source" rev-parse HEAD)"
cmp -- "$baseline_objects/$target" "$root/baseline/lib/libggml-cuda.so.1.2.0"

"${clean[@]}" cmake -S "$root/source" -B "$build" -DGGML_CUDA_TU116_DP4A="${TU116_DP4A:-ON}" -DGGML_CUDA_TU116_MMVQ=ON

mapfile -t sources < <(rg -l 'mmq\.cuh' "$root/source/$cuda_subdir" -g '*.cu' | sed "s#^$root/source/$cuda_subdir/##" | sort)
objects=()
for src in "${sources[@]}" mmvq.cu; do
    objects+=("$object_dir/$src.o")
done
"${clean[@]}" ninja -C "$build" -j "${JOBS:-10}" "${objects[@]}"

# The exact baseline objects provide the unchanged kernels.
cd "$build"
link=$(ninja -t commands "$target" | tail -1)
mkdir -p bin
cp -an "$root/baseline/lib/." "$build/bin/"
ROOT_OBJECTS="$baseline_objects" LINK_COMMAND="$link" python3 - <<'PY'
import os
from pathlib import Path
import shlex
import shutil

baseline = Path(os.environ["ROOT_OBJECTS"])
for word in shlex.split(os.environ["LINK_COMMAND"]):
    if word.startswith("ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/") and word.endswith(".cu.o"):
        dst = Path(word)
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(baseline / dst, dst)
PY
"${clean[@]}" /bin/bash -c "$link"
mkdir -p "$candidate"
cp -an "$root/baseline/." "$candidate/"
cp -- "$build/$target" "$candidate/lib/libggml-cuda.so.1.2.0"
env -u LD_PRELOAD -u LD_AUDIT LD_LIBRARY_PATH=/opt/llama/lib:/opt/MATLAB/R2026b/sys/cuda/glnxa64/cuda/lib64 \
    ldd "$candidate/bin/llama-server"

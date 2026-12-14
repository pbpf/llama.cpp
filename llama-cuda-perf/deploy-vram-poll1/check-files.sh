#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
here=$PWD
prefix=$(realpath "$1")
export PATH=/usr/local/cuda-13.0/bin:/usr/bin:/bin
unset LD_LIBRARY_PATH LD_PRELOAD LD_AUDIT LIBRARY_PATH CUDA_HOME CUDA_PATH CUDAToolkit_ROOT
(cd "$prefix" && sha256sum --quiet -c "$here/release.sha256")
test -z "$(find "$prefix/bin" "$prefix/lib" -type d -name ".previous-*" -prune -o -type l -print -quit)"
for f in "$prefix"/bin/* "$prefix"/lib/*.so;do
    ldd "$f"
done > "$here/$2.ldd"
! grep -E 'not found|/home/benchmark/.local/opt/|/opt/MATLAB/' "$2.ldd" || exit 3
grep -q 'libcudart.so.13 => /usr/local/cuda-13.0/' "$2.ldd"
grep -q 'libcublas.so.13 => /usr/local/cuda-13.0/' "$2.ldd"
if [[ "$prefix" != /opt/llama ]]; then ! grep -q '/opt/llama/lib/' "$2.ldd" || exit 4; fi
"$prefix/bin/llama-server" --version

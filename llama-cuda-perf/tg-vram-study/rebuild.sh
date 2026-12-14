#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>bench.lock
flock -n 9
export PATH=/usr/local/cuda-13.0/bin:/usr/bin:/bin
unset CMAKE_PREFIX_PATH CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH LD_LIBRARY_PATH LIBRARY_PATH CUDA_PATH CUDA_HOME CUDAToolkit_ROOT LD_PRELOAD
(cd reference; git apply --check --whitespace=error ../compact-prefetch.patch)
python3 -B build.py control
python3 -B narrow.py
python3 -B stage.py sham
python3 -B stage.py stream
cat obj/narrow/change.patch obj/stream/change.patch |cmp - compact-prefetch.patch

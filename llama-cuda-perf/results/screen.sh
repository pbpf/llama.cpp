#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python3 - <<'PY'
import benchmark
import shutil
assert benchmark.production_is_idle()
assert benchmark.gpu_memory(shutil.which("nvidia-smi")) < 300
PY
params='type_a=(q8_0|q4_K|q5_K|q6_K|iq4_xs),type_b=f32,.*m=(128|256|512|1024|2048|4096),n=(1|16|32|64|128|512),k=(128|256|512|1024|2048|4096|8192),'
env -i PATH=/usr/local/cuda-13.0/bin:/usr/bin:/bin LANG=C.UTF-8 HOME=/home/benchmark \
   ../candidate/bin/test-backend-ops test -b CUDA0 -o MUL_MAT,MUL_MAT_ID -p "$params" > correctness-first.log 2>&1 || { tail -30 correctness-first.log; exit 1; }
tail -8 correctness-first.log
python3 benchmark.py screen-baseline ../baseline/bin/llama-server --no-spec --cases copy sampling
python3 benchmark.py screen-dp4a-warp4 ../candidate/bin/llama-server --no-spec --cases copy sampling --q8-rows 4
python3 benchmark.py screen-dp4a-warp8 ../candidate/bin/llama-server --no-spec --cases copy sampling --q8-rows 8
python3 benchmark.py screen-dp4a-only ../candidate/bin/llama-server --no-spec --cases copy sampling --q8-rows 0

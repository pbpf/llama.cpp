#!/bin/bash
set -euo pipefail
study=$(cd -- "$(dirname -- "$0")" && pwd -P)
src="$study/../source/ggml"
python3 - "$study" <<'PY'
from pathlib import Path
import sys
study = Path(sys.argv[1])
body = (study / "mmvq.cu").read_text()
start = body.index("template<int rows_per_block>\nstatic __global__ void mul_mat_vec_q8_0_warp_rows")
end = body.index("#endif\n\nstatic void mul_mat_vec_q_switch_type(", start)
(study / "measured-kernels.cu.inc").write_text(body[start:end])
PY
env -i PATH=/usr/local/cuda-13.0/bin:/usr/bin:/bin LANG=C.UTF-8 /usr/local/cuda-13.0/bin/nvcc \
  -O3 --std=c++17 -arch=sm_75 -I "$src/include" -I "$src/src" -I "$src/src/ggml-cuda" \
  "$study/q8-shape-bench.cu" -o "$study/q8-shape-bench"

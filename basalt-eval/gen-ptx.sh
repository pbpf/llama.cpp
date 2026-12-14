#!/bin/bash
set -eu
nvcc -DBASALT_CUDA_CC=75 -I upstream/include -O3 -DNDEBUG -std=c++20 --gpu-architecture=compute_75 --ptx upstream/src/models/qwen4exp/kernels/dense_tc.cu -o dense_tc-sm75.ptx
python3 - <<'PY'
from pathlib import Path
import re
s=Path("dense_tc-sm75.ptx").read_text()
b=re.findall(r'\.entry\s+(\S+)\s*\(.*?\{(.*?)\}',s,re.S)
print('kernels',len(b),'with trap',sum('trap;' in code for _,code in b))
for name,code in b:
    if 'dense_tc_kernel' in name:
        print(name,code.strip()[:380])
        break
PY
nvcc -DBASALT_CUDA_CC=120 -I upstream/include -O3 -DNDEBUG -std=c++20 --gpu-architecture=compute_120 --ptx upstream/src/models/qwen4exp/kernels/dense_tc.cu -o dense_tc-sm120.ptx
python3 -B compare-ptx.py

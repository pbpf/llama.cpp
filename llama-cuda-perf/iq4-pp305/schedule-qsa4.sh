#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for i in {1..620}; do
    grep -q '^six2-1280-32-guard long16384' tests.log && break
    sleep 1
done
grep -q '^six2-1280-32-guard long16384' tests.log
python3 -Bu qsa4.py >compile-qsa4.log 2>&1
python3 -B - <<'PY'
from pathlib import Path
import shutil
for tag in ['fused','ptx']:
    # Pair the same model code with each independent CUDA backend.
    dest=Path('qsa4'+tag)
    assert not dest.exists()
    shutil.copytree('qsa4',dest,symlinks=True)
    shutil.copy2(Path(tag)/'lib/libggml-cuda.so.1.2.0',dest/'lib/libggml-cuda.so.1.2.0')
patch=Path('qsa4.patch').read_bytes()
for tag in ['fused','ptx']:
    Path('qsa4'+tag+'.patch').write_bytes(patch+(Path('obj')/tag/'cuda.patch').read_bytes())
PY
printf '%s\n' six1-1280-32-qsa4 six3-1280-32-guard six1-1280-32-qsa4fused six1-1280-32-qsa4ptx > qsa4.txt
bash teams.sh --allow-idle-unload qsa4.txt

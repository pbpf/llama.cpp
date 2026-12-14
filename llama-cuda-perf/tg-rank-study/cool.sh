#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for j in "$@"; do
    sleep 25
    python3 -B - "$j" <<'PY'
import sys,time,subprocess
from pathlib import Path
s=next(p/'temp' for p in Path('/sys/class/thermal').glob('thermal_zone*') if (p/'type').read_text().strip()=='x86_pkg_temp')
for i in range(13):
    cpu=int(s.read_text())/1000
    gpu=int(subprocess.check_output(['/usr/local/bin/nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],text=True))
    print(sys.argv[1],i,cpu,gpu,flush=True)
    if cpu<=65 and gpu<=54:break
    time.sleep(3)
PY
    bash trial.sh "$j"
done

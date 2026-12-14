#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -B audit-packages.py > package-audit.txt
python3 -B route-eval.py core-A3 core-B3 core-B4 core-A4 > core-accounting.txt
python3 -B route-eval.py screen-A2 screen-C1 screen-C2 screen-A3 > screen-accounting.txt
python3 -B route-eval.py twin-C1 twin-A1 > twin-accounting.txt
for g in core screen twin; do python3 -B group-audit.py "$g" > "$g-results.txt"; done
python3 -B make-report.py
python3 -B - <<'PY'
import re
from pathlib import Path
for x in ['report.md','README.md','../tg-rank-study/report.md','../tg-rank-study/README.md','../tg-adaptive-study/README.md','../tg-adaptive-study/report.md']:
    f=Path(x)
    for path in re.findall(r'\]\(([^)]+)\)',f.read_text()):
        assert (f.parent/path).exists(), (x,path)
print('All report and reference links resolved')
PY
tail -n 8 package-audit.txt
cat twin-results.txt

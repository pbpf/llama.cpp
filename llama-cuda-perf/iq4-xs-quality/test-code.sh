#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
env -i PATH=/usr/bin:/bin LANG=C.UTF-8 python3 -IBS -c 'import runpy,tempfile
tempfile.gettempdir()
runpy.run_path("random_checks.py",run_name="__main__")' "$@"

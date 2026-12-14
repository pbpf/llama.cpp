#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
python3 -Bu suite.py qk iq 2>&1|tee -a run.log

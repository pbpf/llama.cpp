#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
ulimit -c 0
python3 -Bu event-suite.py "$@" 2>&1|tee -a tests.log

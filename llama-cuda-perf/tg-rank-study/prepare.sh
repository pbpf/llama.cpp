#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
env -i HOME=/home/benchmark LANG=C.UTF-8 PATH=/usr/local/cuda-13.0/bin:/usr/bin:/bin bash build-and-test.sh rank
python3 -B check-release.py > release-check.txt
python3 -B verify-replay.py | tee accounting.txt

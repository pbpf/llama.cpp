#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
test -s fixed.tsv
test ! -f logs/STOP
sha256sum -c build.sha256 >logs/verified-vision.txt
./vision.sh --test |& tee -a logs/vision.log
test ! -f logs/STOP
sleep 8
python3 -Bu bench/vision-ab.py --run |& tee -a logs/vision-ab.log
test ! -f logs/STOP
sleep 8
python3 -Bu bench/preset-check.py |& tee -a logs/preset.log

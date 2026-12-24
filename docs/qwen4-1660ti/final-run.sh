#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test ! -f logs/STOP
sha256sum -c build.sha256 >logs/verified-before.txt
python3 -Bu bench/confirm.py --run |& tee -a logs/confirm.log
python3 -B bench/report-trials.py |tee logs/validation.txt
sleep 8
test ! -f logs/STOP
python3 -Bu bench/ab.py fixedA:A fixedB:B "fixedF:$(cat candidate.txt)" |& tee logs/fixed.log
python3 -B bench/compare-fixed.py |tee logs/fixed-check.txt

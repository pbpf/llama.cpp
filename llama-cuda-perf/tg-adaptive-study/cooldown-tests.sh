#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -Bu runtime.py cool-{B1,A1,A2,B2} > cool-observe.log &
observe=$!
sed -e 's/fixed-B2.input/cool-B2.input/' -e 's/thermals.done/cool-thermals.done/' temperatures.py > cool-temperatures.py
python3 -Bu cool-temperatures.py > cool-temperatures.txt &
watch=$!
trap 'kill "$observe" "$watch" 2>/dev/null || true' EXIT
bash cool.sh cool-B1 cool-A1 cool-A2 cool-B2 > cooldown.log 2>&1
wait "$watch"
wait "$observe"

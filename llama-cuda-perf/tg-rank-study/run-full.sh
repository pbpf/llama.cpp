#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
runs=(free-A1 free-B1 free-B2 free-A2 fixed-B1 fixed-A1 fixed-A2 fixed-B2)
test ! -e trial.log
python3 -Bu runtime.py "${runs[@]}" > observe.log &
observe=$!
python3 -Bu temperatures.py > temperatures.txt &
watch=$!
trap 'kill "$observe" "$watch" 2>/dev/null || true' EXIT
bash trial.sh "${runs[@]}" > trial.log 2>&1
wait "$observe"
wait "$watch"
python3 -B score.py > trial-results.txt
python3 -B validation.py > validation.txt
cat trial-results.txt

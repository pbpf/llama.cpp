#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
d=../tg-rank-study
mkdir "$d"
for f in sim.cpp check-policy.cpp sim-alt.inc sim-alt.cpp rank-screen.py rank-screen.sh reuse.py build.py build-and-test.sh make-policy.py bench.sh benchmark.py runtime.py temperatures.py validation.py score.py analysis.py check-release.py trial.sh cool.sh stats.py traces.py prompt-*.json sample-tape.cpp sample-tape.so record-A.tokens record-A.settings.json separate.bin series.bin; do cp -p "$f" "$d/"; done
ln -s ../tg-adaptive-study/reference "$d/reference"
mkdir "$d/obj"
cp -p obj/llama-{graph,context}.cpp.o "$d/obj"
grep '"label": "record-A"' benchmarks.jsonl > "$d/benchmarks.jsonl"
test "$(wc -l < "$d/benchmarks.jsonl")" = 4
cd "$d"
sed -i -e "s/'tg-adaptive'/'tg-adaptive-rank'/g" -e 's@obj/tg-adaptive/@obj/tg-adaptive-rank/@g' score.py validation.py check-release.py
sed -i 's/variant=tg-adaptive$/variant=tg-adaptive-rank/' trial.sh
sed -i 's/build.py tg-adaptive /build.py tg-adaptive-rank /' build-and-test.sh

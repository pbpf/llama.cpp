#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
start=$(ls -t -- *.before | head -1)
for i in {1..380}; do
    if grep -q '^[0-9T:-]* fixedsix1-1280-32-qsa4fused$' tests.log || [[ -e "${start%.before}.after" ]]; then break; fi
    sleep 1
done
grep -q '^[0-9T:-]* fixedsix1-1280-32-qsa4fused$' tests.log
[[ ! -e "${start%.before}.after" && ! -e finish-after-run ]]
touch finish-after-run
for i in {1..150}; do
    [[ -e "${start%.before}.after" ]] && break
    sleep 1
done
cmp "${start%.before}.after" initial.snapshot
unlink finish-after-run
grep -q '^fixedsix1-1280-32-qsa4fused long16384' tests.log
cmp next.txt <(printf '%s\n' six1-1280-32-qsa2fused fixedsix1-1280-32-qsa2fused six2-1280-32-qsa2fused)
mv next.txt last-screen.txt
bash teams.sh --allow-idle-unload last-screen.txt

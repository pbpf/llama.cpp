#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
grep -q '^VERIFIED$' backup.log
umask 077
python3 -Bu switch.py install | tee activation.log
bash post-hash.sh > verify-weights.log 2>&1 &
hashes=$!
rc=0
python3 -Bu verify.py > smoke.log 2>&1 || rc=$?
cat smoke.log
wait "$hashes" || rc=2
cat verify-weights.log
exit "$rc"

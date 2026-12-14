#!/bin/bash
set -eu
ulimit -c 0
variant=$1
shift
label="mtp-$variant"
test ! -e "$label.log"
extra=$(python3 -B -c 'import sys,json;print(json.dumps(sys.argv[1:]))' "$@" -lv 4)
bash bench.sh "$label" tg-k-scales --mtp 1 --extra "$extra" --n-predict 48 --cases original > "$label.log" 2>&1 || true
tail -n 3 "$label.log"
grep -Ei 'failed|mtp draft|compute buffer|allocating|error|invalid|kv buffer size|assert|speculative decoding' "$label.server.log"|tail -n 13

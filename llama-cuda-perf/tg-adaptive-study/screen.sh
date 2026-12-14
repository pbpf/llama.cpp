#!/bin/bash
set -euo pipefail
export TG_FIXED_INPUT="$PWD/record-A.tokens"
test "$(stat -c %s "$TG_FIXED_INPUT")" -eq 3136
for entry in "$@"; do
    label="test-$entry"
    export TG_POLICY="${entry%_*}"
    export TG_STATS="$PWD/$label.bin"
    bash bench.sh "$label" tg-adaptive-screen --route-trace --cases copy original sampling | tee "$label.log"
done

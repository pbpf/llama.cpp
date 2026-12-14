#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>bench.lock
flock -n 9
test "$#" -gt 0
(cd reference; git apply --check --whitespace=error ../compact-prefetch.patch)
cat obj/narrow/change.patch obj/stream/change.patch |cmp - compact-prefetch.patch
python3 -B test-prefix.py |tee prefix-check.log
python3 -B compare.py "$@" > comparison.log
python3 -B summarize.py "$@"
python3 -B audit.py "$@" > audit.log
tail -1 audit.log

#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
old=/opt/llama/bin/llama-server
new=./run-qwen4-fast.sh

old_short() {
  python3 benchmark.py "final-old-$1" "$old" --cases copy original sampling
}
new_short() {
  python3 benchmark.py "final-new-$1" "$new" --no-spec \
    --extra '["--parallel","1"]' --cases copy original sampling
}

old_short A
new_short A
new_short B
old_short B
old_short C
new_short C
python3 benchmark.py final-new-long "$new" --no-spec \
  --extra '["--parallel","1"]' --cases long16384

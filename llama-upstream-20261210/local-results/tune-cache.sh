#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
new=../build-sm75/bin/llama-server

probe() {
  local label=$1
  shift
  if ! python3 benchmark.py "$label" "$new" --no-spec "$@"; then
    printf 'Test failed: %s\n' "$label" >&2
    tail -12 "$label.server.log" >&2
  fi
}

for budget in 512 768; do
  args=$(jq -cn --arg budget "$budget" '["--parallel","1","--moe-cache-mib",$budget,"--moe-cache-cpu-share","0.9","--backend-sampling"]')
  probe "upstream-cache$budget-sampling" --extra "$args"
done

for budget in 256 384 512; do
  args=$(jq -cn --arg budget "$budget" '["--parallel","1","--moe-cache-mib",$budget,"--moe-cache-cpu-share","0.9",
    "--spec-type","draft-mtp","--spec-draft-n-max","1","--spec-draft-type-k","q4_0","--spec-draft-type-v","q4_0","--spec-draft-n-ubatch","128"]')
  probe "upstream-cache$budget-mtp1" --extra "$args"
done

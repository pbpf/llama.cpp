#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
old=/opt/llama/bin/llama-server
new=../build-sm75/bin/llama-server
shared='["--parallel","1","--spec-type","draft-mtp","--spec-draft-n-max","1","--spec-draft-type-k","q8_0","--spec-draft-type-v","q8_0","--spec-draft-n-ubatch","128"]'

probe() {
  local label=$1
  shift
  if ! python3 benchmark.py "$label" "$@"; then
    printf 'Test failed: %s\n' "$label" >&2
    tail -12 "$label.server.log" >&2
  fi
}

probe installed-slot1 "$old" --extra '["--parallel","1"]'
probe upstream-mtp1-slot1 "$new" --no-spec --extra "$shared"

for match in 8 12; do
  args=$(jq -c --arg match "$match" 'map(if . == "draft-mtp" then "ngram-mod,draft-mtp" else . end)
    + ["--spec-ngram-mod-n-match",$match,"--spec-ngram-mod-n-max","8","--spec-ngram-mod-n-min","0"]' <<<"$shared")
  probe "upstream-mtp1-ngram$match" "$new" --no-spec --extra "$args"
done

args=$(jq -c 'map(if . == "q8_0" then "q4_0" else . end)' <<<"$shared")
probe upstream-mtp1-draft-q4 "$new" --no-spec --extra "$args"

args=$(jq -c '. + ["--threads","6","--threads-batch","8","--cpu-mask","3f","--cpu-strict","1","--cpu-mask-batch","fff","--cpu-strict-batch","0"]' <<<"$shared")
probe upstream-mtp1-threads6 "$new" --no-spec --extra "$args"

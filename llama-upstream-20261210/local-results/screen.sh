#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
old=/opt/llama/bin/llama-server
new=../build-sm75/bin/llama-server

for binary in "$new" ../build-sm75/bin/llama-cli ../build-sm75/bin/llama-bench; do
  [[ -x "$binary" ]]
  readelf -d "$binary" | rg 'RPATH|RUNPATH'
  resolution=$(env -u LD_PRELOAD -u LD_AUDIT \
    LD_LIBRARY_PATH=/opt/llama/lib:/opt/MATLAB/R2026b/sys/cuda/glnxa64/cuda/lib64 ldd "$binary")
  printf '%s\n' "$resolution"
  if rg -q '=> /opt/(llama/lib|MATLAB)|not found' <<<"$resolution"; then
    exit 1
  fi
done > library-audit.log

probe() {
  local label=$1
  shift
  if ! python3 benchmark.py "$label" "$@"; then
    printf 'Test failed: %s\n' "$label" >&2
    tail -14 "$label.server.log" >&2
    return 0
  fi
}

probe installed-preset "$old"
probe upstream-preset "$new"
probe installed-nospec "$old" --no-spec
probe upstream-nospec "$new" --no-spec

probe upstream-ngram-simple "$new" --no-spec --n-predict 128 --extra \
  '["--spec-type","ngram-simple","--spec-ngram-simple-size-n","8","--spec-ngram-simple-size-m","6"]'
probe upstream-mtp1 "$new" --no-spec --n-predict 128 --extra \
  '["--spec-type","draft-mtp","--spec-draft-n-max","1","--spec-draft-type-k","q8_0","--spec-draft-type-v","q8_0","--spec-draft-n-ubatch","128"]'
probe upstream-mtp2 "$new" --no-spec --n-predict 128 --extra \
  '["--spec-type","draft-mtp","--spec-draft-n-max","2","--spec-draft-type-k","q8_0","--spec-draft-type-v","q8_0","--spec-draft-n-ubatch","128"]'
probe upstream-mtp-combined "$new" --no-spec --n-predict 128 --extra \
  '["--spec-type","ngram-simple,draft-mtp","--spec-ngram-simple-size-n","8","--spec-ngram-simple-size-m","6","--spec-draft-n-max","2","--spec-draft-type-k","q8_0","--spec-draft-type-v","q8_0","--spec-draft-n-ubatch","128"]'
probe upstream-threads6 "$new" --no-spec --n-predict 128 --extra \
  '["--threads","6","--threads-batch","8","--cpu-mask","3f","--cpu-strict","1","--cpu-mask-batch","fff","--cpu-strict-batch","0"]'
probe upstream-nospec-gpu-sampling "$new" --no-spec --n-predict 128 --extra \
  '["--backend-sampling"]'
probe upstream-moe-cache "$new" --no-spec --n-predict 128 --extra \
  '["--moe-cache-mib","512","--moe-cache-cpu-share","0.9"]'

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum /opt/llama/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf > post-first.sha256 &
worker=$!
sha256sum /opt/llama/models/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf > post-second.sha256
wait "$worker"
cat post-first.sha256 post-second.sha256 > installed.sha256
test "$(cut -c1-64 post-first.sha256)" = "$(head -n1 backup/snapshots.sha256|cut -c1-64)"
test "$(cut -c1-64 post-second.sha256)" = "$(tail -n1 backup/original.sha256|cut -c1-64)"
cat installed.sha256
echo VERIFIED

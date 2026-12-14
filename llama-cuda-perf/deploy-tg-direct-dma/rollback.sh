#!/bin/bash
set -euo pipefail
stage=$(cd -- "$(dirname -- "$0")" && pwd -P)
unit=llama-vision.service
name=60-tg-direct-dma.conf
dropin="$HOME/.config/systemd/user/$unit.d/$name"
exec 9>"$HOME/.local/state/llama.cpp/install.lock"
flock -n 9
cmp -- "$stage/$name" "$dropin"
rm -- "$dropin"
systemctl --user daemon-reload
systemctl --user restart "$unit"
curl --noproxy '*' -fsS --retry-connrefused --retry 10 --retry-delay 1 \
    --max-time 4 http://127.0.0.1:8081/health

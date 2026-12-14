#!/bin/bash
set -euo pipefail
source "$(dirname -- "$0")/entrypoints.sh"
exec 9>"$HOME/.local/state/llama.cpp/install.lock"
flock -n 9
restore

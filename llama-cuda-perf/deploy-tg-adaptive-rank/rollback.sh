#!/bin/bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
if [[ -d backup ]]; then cd backup; fi
python3 -Bu switch.py rollback
sha256sum --check original.sha256

#!/bin/bash
# Start the isolated UI on loopback only. The 8081 router always stays up.
set -euo pipefail
cd -- "$(dirname -- "$0")"
unset LD_PRELOAD LD_AUDIT LD_LIBRARY_PATH PYTHONPATH PYTHONHOME PRIVATE_FIRST_SHARD
exec /usr/bin/python3 -Bu bench/vision.py "$@"

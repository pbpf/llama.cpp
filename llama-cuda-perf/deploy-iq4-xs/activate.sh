#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
umask 077
test -s ready
test -s backup.sha256
test -s IQ4_XS.sha256
python3 -B save_recovery.py
python3 -Bu deploy.py apply

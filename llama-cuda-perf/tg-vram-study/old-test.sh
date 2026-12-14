#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
old=$(readlink -f ../deploy-tg-adaptive-rank/backup/models/*-00001-of-00002.gguf)
test -f "$old"
cmp <(tail -n1 ../deploy-tg-adaptive-rank/backup/snapshots.sha256) <(sha256sum "$old")
date -Iseconds
python3 -Bu observe.py narold1 narrow old

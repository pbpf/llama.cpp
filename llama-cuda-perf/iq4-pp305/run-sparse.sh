set -euo pipefail
cd "$(dirname "$0")"
for i in {1..70};do test -e 142602.after || grep -q '^six1-1280-48-pipe long16384' tests.log && break; sleep 1;done
grep -q '^six1-1280-48-pipe long16384' tests.log
python3 -Bu sparse.py >compile-sparse.log 2>&1 || { tail -12 compile-sparse.log; exit 1; }
printf '%s\n' six1-1280-32-sparse six1-1280-32-guard >sparse.txt
bash teams.sh --allow-idle-unload sparse.txt

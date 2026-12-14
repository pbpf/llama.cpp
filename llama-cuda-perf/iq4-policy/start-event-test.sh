#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
for i in {1..645};do
    [[ -e 135132.after ]] && break
    sleep 1
done
cmp 135132.before 135132.after
grep -q '^fixedsix1-1280-32-guard long16384' tests.log
[[ ! -e next.txt ]]
python3 -B eventwait.py >eventwait.log 2>&1 || { tail -12 eventwait.log; exit 1; }
tail -3 eventwait.log
git -C ../llama.cpp-qwen4-1660ti apply --check "$PWD"/iq4-event.patch
printf 'finalsix%s-1280-32-event\n' 1 2 3 4 5 > eventplan.txt
bash events.sh --allow-idle-unload eventplan.txt

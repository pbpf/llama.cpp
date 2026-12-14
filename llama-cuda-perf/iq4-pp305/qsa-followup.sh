#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for i in {1..460}; do
    grep -q '^six1-1280-32-qsa4ptx long16384' tests.log && break
    sleep 1
done
grep -q '^six1-1280-32-qsa4ptx long16384' tests.log
[[ ! -e next.txt ]]
python3 -Bu qsa4.py 2 >compile-qsa2.log 2>&1
# The validated input tape comes from normal guard generation with this cache budget.
cp ../iq4-policy/probe-1280-32-guard.tokens guard-reference.tokens
cp ../iq4-policy/sample-tape.so .
sed -i 's@trace-896-32-base.tokens@guard-reference.tokens@' run-team.sh
sha256sum prompt*json *team*.py *team*.sh benchmark.py profile.sh capture.py sample-tape.so guard-reference.tokens > teams.sha256
printf '%s\n' six1-1280-32-qsa2 six2-1280-32-qsa4 fixedsix1-1280-32-guard fixedsix1-1280-32-qsa4 >followup.txt
bash teams.sh --allow-idle-unload followup.txt

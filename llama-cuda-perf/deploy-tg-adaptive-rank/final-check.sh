#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
pkdir="$HOME/.local/opt/llama.cpp/7de1119-tg-adaptive-rank"
( cd "$pkdir"; sha256sum -c --quiet "$OLDPWD/release.sha256" )
( cd backup; sha256sum -c --quiet SHA256SUMS; bash -n rollback.sh )
cmp /opt/llama/model.ini model.ini.installed
cmp 70-tg-adaptive-rank.conf "$HOME/.config/systemd/user/llama-vision.service.d/70-tg-adaptive-rank.conf"
python3 -B check-restore.py
systemctl --user show llama-vision.service -p MainPID -p ActiveState -p NRestarts
python3 -B - <<'PY'
import switch as s
import json
report=json.load(open('verify-production.json'))
assert report['router_pid']==int(s.system('show',s.unit,'-p','MainPID','--value'))
assert s.request('health')['status']=='ok'
print(s.request('health'))
models=s.request('v1/models')['data']
print({r['id']:r['status']['value'] for r in models})
args=next(r['status']['args'] for r in models if r['id']==report['model'])
for k in '--moe-cache-mib --ubatch-size --ctx-size --spec-type'.split():print(k,args[args.index(k)+1])
assert s.drop.read_bytes()==(s.backup/s.drop.name).read_bytes()
PY
echo 'All checks passed'

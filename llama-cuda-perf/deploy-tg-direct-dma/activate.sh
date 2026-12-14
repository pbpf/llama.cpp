#!/bin/bash
set -euo pipefail
stage=$(cd -- "$(dirname -- "$0")" && pwd -P)
unit=llama-vision.service
unitdir="$HOME/.config/systemd/user"
dropdir="$unitdir/$unit.d"
name=60-tg-direct-dma.conf
backup="$stage/backup"
binary=$(readlink -f -- /opt/llama/bin/llama-server)
test "$binary" = "$HOME/.local/opt/llama.cpp/7de1119-tg-k-scales/bin/llama-server"
exec 9>"$HOME/.local/state/llama.cpp/install.lock"
flock -n 9
test ! -e "$dropdir/$name"
cmp "$binary" "$stage/../tg-k-scales/bin/llama-server"
for lib in libggml-cpu.so.1.2.0 libggml-cuda.so.1.2.0; do
    cmp "$(dirname -- "$binary")/../lib/$lib" "$stage/../tg-k-scales/lib/$lib"
done

umask 077
mkdir -p -- "$backup"
cp -p -- /opt/llama/model.ini "$unitdir/$unit" "$dropdir/50-tg-shared.conf" "$backup/"
if [[ ! -e "$backup/bin" ]]; then
    cp -a -- /opt/llama/bin "$backup/bin"
fi
curl --noproxy '*' -fsS --max-time 5 http://127.0.0.1:8081/v1/models > "$backup/catalog.json"
python3 - "$backup/catalog.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as f:
    models = json.load(f)["data"]
if not models or any(row["status"]["value"] != "unloaded" for row in models):
    sys.exit("正式服务有模型正在加载或使用，暂缓重启")
PY
test "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1)" -le 300

health() {
    curl --noproxy '*' -fsS --retry-connrefused --retry 10 --retry-delay 1 \
        --max-time 4 http://127.0.0.1:8081/health
}

recover() {
    local status=$1
    trap - ERR INT TERM
    if [[ -f "$dropdir/$name" ]] && cmp -s -- "$stage/$name" "$dropdir/$name"; then
        rm -- "$dropdir/$name"
        systemctl --user daemon-reload
        systemctl --user restart "$unit"
        health
    fi
    exit "$status"
}

temp=$(mktemp "$dropdir/.tg-direct-dma.XXXXXX")
install -m 644 -- "$stage/$name" "$temp"
trap 'recover $?' ERR
trap 'recover 130' INT
trap 'recover 143' TERM
mv -T -- "$temp" "$dropdir/$name"
systemctl --user daemon-reload
systemctl --user restart "$unit"
systemctl --user is-active "$unit"
health
pid=$(systemctl --user show "$unit" -p MainPID --value)
python3 "$stage/verify.py" "$pid"
cmp /opt/llama/model.ini "$backup/model.ini"
diff -qr --no-dereference /opt/llama/bin "$backup/bin"
test "$(systemctl --user show "$unit" -p MainPID --value)" = "$pid"
health
trap - ERR INT TERM

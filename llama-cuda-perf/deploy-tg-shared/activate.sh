#!/bin/bash
set -euo pipefail
stage=$(cd -- "$(dirname -- "$0")" && pwd -P)
backup="$stage/backup"
lab=$(dirname -- "$stage")
src="$lab/tg-shared"
unit=llama-vision.service
unitdir="$HOME/.config/systemd/user"
drop="$unitdir/$unit.d/50-tg-shared.conf"
release="$HOME/.local/opt/llama.cpp/7de1119-tg-shared"
exec 9>"$HOME/.local/state/llama.cpp/install.lock"
flock -n 9
test ! -e "$release"
test ! -e "$drop"
cmp -- "$unitdir/$unit" "$backup/$unit"
cmp -- /opt/llama/model.ini "$backup/model.ini"
diff -qr --no-dereference /opt/llama/bin "$backup/bin"
(cd "$backup" && sha256sum --quiet -c SHA256SUMS)
tmp=$(mktemp -d "$HOME/.local/opt/llama.cpp/.tg-shared.XXXXXX")
mkdir "$tmp/bin" "$tmp/lib"
while read -r name; do
  test -x "$src/bin/$name"
  cp -p -- "$src/bin/$name" "$tmp/bin/"
  cmp -- "$tmp/bin/$name" "$src/bin/$name"
done < "$backup/entrypoints.txt"
cp -a -- "$src"/lib/*.so* "$tmp/lib/"
for lib in "$tmp"/lib/*; do cmp -- "$lib" "$src/lib/${lib##*/}"; done
chmod 755 "$tmp"
mv -T -- "$tmp" "$release"
env -u LD_LIBRARY_PATH -u LD_PRELOAD -u LD_AUDIT "$release/bin/llama-server" --version
curl -fsS --noproxy '*' --max-time 5 http://127.0.0.1:8081/v1/models | python3 -c 'import json,sys; models=json.load(sys.stdin)["data"]; sys.exit(0 if models and all(x["status"]["value"]=="unloaded" for x in models) else "服务正在使用，已停止切换")'
recover() {
  local status=$1
  trap - ERR INT TERM
  "$backup/rollback.sh"
  exit "$status"
}
trap 'recover $?' ERR
trap 'recover 130' INT
trap 'recover 143' TERM
systemctl --user stop "$unit"
while read -r name; do
  temp=$(mktemp "/opt/llama/bin/.$name.deploy.XXXXXX")
  ln -sfn -- "$release/bin/$name" "$temp"
  mv -Tf -- "$temp" "/opt/llama/bin/$name"
done < "$backup/entrypoints.txt"
mkdir -p -- "$(dirname -- "$drop")"
install -m 644 -- "$stage/50-tg-shared.conf" "$drop"
systemctl --user daemon-reload
systemctl --user start "$unit"
pid=$(systemctl --user show "$unit" -p MainPID --value)
python3 "$lab/../llama-upstream-20261210/local-results/deploy/verify-router.py" 8081 "$pid" "$release" > "$stage/verify-production.json"
python3 "$stage/verify-decode.py"
while read -r name; do test "$(readlink -f "/opt/llama/bin/$name")" = "$release/bin/$name"; done < "$backup/entrypoints.txt"
systemctl --user is-active "$unit"
trap - ERR INT TERM

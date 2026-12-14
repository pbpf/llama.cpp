#!/bin/bash
set -euo pipefail
source "$(dirname -- "$0")/entrypoints.sh"
lab=$(dirname -- "$stage")
src="$lab/tg-k-scales"
exec 9>"$HOME/.local/state/llama.cpp/install.lock"
flock -n 9

cmp -- "$unitdir/$unit" "$backup/$unit"
cmp -- "$unit_drop" "$backup/50-tg-shared.conf"
cmp -- /opt/llama/model.ini "$backup/model.ini"
diff -qr --no-dereference /opt/llama/bin "$backup/bin"
(cd "$backup" && sha256sum --quiet -c SHA256SUMS)
test "$(sha256sum "$src/lib/libggml-cpu.so.1.2.0" | cut -d' ' -f1)" = 6e42e17d15e912c36fe49fe60256bcc3aa3a8f722afcc9c4a551f4c0091e6de6

if [[ ! -d "$release" ]]; then
  draft=$(mktemp -d "$prefix/.tg-k-scales.XXXXXX")
  mkdir -- "$draft/bin" "$draft/lib"
  while read -r name; do
    test -x "$src/bin/$name"
    cp -p -- "$src/bin/$name" "$draft/bin/"
  done < "$backup/entrypoints.txt"
  cp -a -- "$src"/lib/*.so* "$draft/lib/"
  chmod 755 "$draft"
  mv -T -- "$draft" "$release"
fi
while read -r name; do
  cmp -- "$src/bin/$name" "$release/bin/$name"
done < "$backup/entrypoints.txt"
for lib in "$src"/lib/*.so*; do
  cmp -- "$lib" "$release/lib/${lib##*/}"
done
env -u LD_LIBRARY_PATH -u LD_PRELOAD -u LD_AUDIT "$release/bin/llama-server" --version
curl -fsS --noproxy '*' --max-time 5 http://127.0.0.1:8081/v1/models | python3 -c 'import json,sys; models=json.load(sys.stdin)["data"]; sys.exit(0 if models and all(x["status"]["value"]=="unloaded" for x in models) else "模型正在使用，暂缓切换")'

recover() {
  local status=$1
  trap - ERR INT TERM
  printf 'Deployment failed, restoring tg-shared.\n' >&2
  restore
  exit "$status"
}
trap 'recover $?' ERR
trap 'recover 130' INT
trap 'recover 143' TERM

systemctl --user stop "$unit"
set_entrypoints "$release"
systemctl --user start "$unit"
systemctl --user is-active "$unit"
health
pid=$(systemctl --user show "$unit" -p MainPID --value)
python3 "$stage/verify.py" "$pid" "$release"
while read -r name; do
  test "$(readlink -f "/opt/llama/bin/$name")" = "$release/bin/$name"
done < "$backup/entrypoints.txt"
test "$(systemctl --user show "$unit" -p MainPID --value)" = "$pid"
health
trap - ERR INT TERM

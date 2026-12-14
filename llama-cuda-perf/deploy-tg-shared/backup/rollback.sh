#!/bin/bash
set -euo pipefail
backup=$(cd -- "$(dirname -- "$0")" && pwd -P)
previous="$HOME/.local/opt/llama.cpp/7de1119"
target="$HOME/.local/opt/llama.cpp/7de1119-tg-shared"
dropdir="$HOME/.config/systemd/user/llama-vision.service.d"
drop="$dropdir/50-tg-shared.conf"
unit=llama-vision.service
if [[ -e "$drop" ]]; then cmp -- "$backup/../50-tg-shared.conf" "$drop"; fi
while read -r name; do
  path="/opt/llama/bin/$name"
  test "$(readlink "$backup/bin/$name")" = "$previous/bin/$name"
  case "$(readlink "$path")" in "$previous/bin/$name"|"$target/bin/$name") ;; *) echo "入口已变更，停止回滚 $path" >&2; exit 1;; esac
done < "$backup/entrypoints.txt"
if [[ ! -d "$previous" ]]; then cp -a -- "$backup/7de1119" "$previous"; fi
diff -qr --no-dereference "$backup/7de1119" "$previous"
systemctl --user stop "$unit"
while read -r name; do
  temp=$(mktemp "/opt/llama/bin/.$name.rollback.XXXXXX")
  ln -sfn -- "$(readlink "$backup/bin/$name")" "$temp"
  mv -Tf -- "$temp" "/opt/llama/bin/$name"
done < "$backup/entrypoints.txt"
if [[ -e "$drop" ]]; then unlink "$drop"; fi
systemctl --user daemon-reload
systemctl --user start "$unit"
systemctl --user is-active "$unit"
curl -fsS --noproxy '*' --retry-connrefused --retry 10 --retry-delay 1 --max-time 10 http://127.0.0.1:8081/health

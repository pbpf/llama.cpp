#!/bin/bash
set -euo pipefail

stage=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
backup="$stage/backup"
prefix="$HOME/.local/opt/llama.cpp"
previous="$prefix/7de1119-tg-shared"
release="$prefix/7de1119-tg-k-scales"
unit=llama-vision.service
unitdir="$HOME/.config/systemd/user"
unit_drop="$unitdir/$unit.d/50-tg-shared.conf"

set_entrypoints() {
  local target=$1 name temporary
  while read -r name; do
    temporary=$(mktemp "/opt/llama/bin/.$name.switch.XXXXXX")
    ln -sfn -- "$target/bin/$name" "$temporary"
    mv -Tf -- "$temporary" "/opt/llama/bin/$name"
  done < "$backup/entrypoints.txt"
}

health() {
  curl --noproxy '*' -fsS --retry-connrefused --retry 10 --retry-delay 1 --max-time 10 http://127.0.0.1:8081/health
}

restore() {
  local name path
  while read -r name; do
    path="/opt/llama/bin/$name"
    case "$(readlink "$path")" in
      "$previous/bin/$name"|"$release/bin/$name") ;;
      *) printf 'Unexpected entrypoint %s\n' "$path" >&2; return 1 ;;
    esac
  done < "$backup/entrypoints.txt"
  if [[ ! -d "$previous" ]]; then
    cp -a -- "$backup/7de1119-tg-shared" "$previous"
  fi
  diff -qr --no-dereference "$backup/7de1119-tg-shared" "$previous"
  systemctl --user stop "$unit"
  set_entrypoints "$previous"
  systemctl --user start "$unit"
  health
}

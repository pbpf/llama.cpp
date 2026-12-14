#!/usr/bin/env bash
set -euo pipefail

backup=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
release="$HOME/.local/opt/llama.cpp/7de1119"
unit_dir="$HOME/.config/systemd/user"
restored=$(mktemp -d)
trap 'rm -rf -- "$restored"' EXIT

(cd "$backup" && sha256sum -c SHA256SUMS)
tar -xf "$backup/llama-b1b770d.tar" -C "$restored" bin
systemctl --user stop llama-vision.service

while IFS= read -r name; do
  target="/opt/llama/bin/$name"
  if [[ "$(readlink -- "$target" 2>/dev/null || true)" != "$release/bin/$name" ]]; then
    continue
  fi
  if [[ -e "$restored/bin/$name" || -L "$restored/bin/$name" ]]; then
    tmp=$(mktemp "/opt/llama/bin/.$name.rollback.XXXXXX")
    rm -- "$tmp"
    cp -a -- "$restored/bin/$name" "$tmp"
    mv -Tf -- "$tmp" "$target"
  else
    rm -- "$target"
  fi
done < "$backup/replaced-entrypoints.txt"

cat "$backup/model.ini" > /opt/llama/model.ini
unit_tmp=$(mktemp "$unit_dir/.llama-vision.rollback.XXXXXX")
cp -p -- "$backup/llama-vision.service" "$unit_tmp"
mv -Tf -- "$unit_tmp" "$unit_dir/llama-vision.service"
systemctl --user daemon-reload
systemctl --user start llama-vision.service
systemctl --user is-active llama-vision.service

#!/usr/bin/env bash
set -euo pipefail

stage=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
backup="$stage/../backup-b1b770d"
release_base="$HOME/.local/opt/llama.cpp"
release="$release_base/7de1119"
unit_dir="$HOME/.config/systemd/user"
unit_file="$unit_dir/llama-vision.service"

cmp -- "$backup/model.ini" /opt/llama/model.ini
cmp -- "$backup/llama-vision.service" "$unit_file"
test -w /opt/llama/bin
test -w /opt/llama/model.ini
test -s "$stage/verify-stage.json"
mkdir -p -- "$release_base"
test ! -e "$release"
staged_release=$(mktemp -d "$release_base/.7de1119.XXXXXX")
cp -a -- "$stage/release/." "$staged_release/"
mv -T -- "$staged_release" "$release"

while IFS= read -r name; do
  test -x "$release/bin/$name"
done < "$backup/replaced-entrypoints.txt"

recover() {
  local code=$1
  trap - ERR INT TERM
  printf 'Deployment verification failed, restoring the backed-up service.\n' >&2
  "$backup/rollback.sh"
  exit "$code"
}
trap 'recover $?' ERR
trap 'recover 130' INT
trap 'recover 143' TERM

systemctl --user stop llama-vision.service
while IFS= read -r name; do
  tmp=$(mktemp "/opt/llama/bin/.$name.deploy.XXXXXX")
  ln -sfn -- "$release/bin/$name" "$tmp"
  mv -Tf -- "$tmp" "/opt/llama/bin/$name"
done < "$backup/replaced-entrypoints.txt"

cat "$stage/model.ini" > /opt/llama/model.ini
unit_tmp=$(mktemp "$unit_dir/.llama-vision.deploy.XXXXXX")
chmod --reference="$unit_file" "$unit_tmp"
cat "$stage/llama-vision.service" > "$unit_tmp"
mv -Tf -- "$unit_tmp" "$unit_file"
systemctl --user daemon-reload
systemctl --user start llama-vision.service

pid=$(systemctl --user show llama-vision.service -p MainPID --value)
python3 "$stage/verify-router.py" 8081 "$pid" "$release" > "$stage/verify-production.json"
systemctl --user is-active llama-vision.service
test "$(readlink -f /opt/llama/bin/llama-server)" = "$release/bin/llama-server"
cmp -- "$stage/model.ini" /opt/llama/model.ini
cmp -- "$stage/llama-vision.service" "$unit_file"
trap - ERR INT TERM

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>"$HOME/.local/state/llama.cpp/install.lock"
flock -n 9
umask 077
f=Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
g=Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf
src="$HOME/Download/$f"
dest="/opt/llama/models/$f"
other="/opt/llama/models/$g"
old="$HOME/.local/opt/llama.cpp/7de1119-tg-k-scales"
test "$(readlink -f /opt/llama/bin/llama-server)" = "$old/bin/llama-server"
test -w "$dest"
test ! -e "$HOME/.config/systemd/user/llama-vision.service.d/70-tg-adaptive-rank.conf"
mkdir -m 700 backup/models
cp -p /opt/llama/model.ini "$HOME/.config/systemd/user/llama-vision.service" backup/
cp -a /opt/llama/bin "$old" "$HOME/.config/systemd/user/llama-vision.service.d" backup/
cp -p ../tg-rank-new/changed-tensors.txt backup/
find /opt/llama/bin -maxdepth 1 -type l -lname "$old/bin/*" -printf '%f\n' | sort > backup/entrypoints.txt
test "$(wc -l < backup/entrypoints.txt)" -eq 17
curl --noproxy '*' -fsS -m 6 http://127.0.0.1:8081/v1/models > backup/catalog.json
systemctl --user show llama-vision.service -p MainPID -p ActiveState -p FragmentPath -p DropInPaths > backup/previous-state.txt
stat -c '%n %s %Y %i %h' "$src" "$dest" "$other" > backup/before.stat
date -Iseconds
if cp --reflink=always -- "$src" "backup/models/$f"; then
    echo "Independent CoW snapshot created. Restoring original tensor extents to backup."
    dd if="$dest" of="backup/models/$f" bs=4M iflag=skip_bytes,count_bytes oflag=seek_bytes skip=22180463712 seek=22180463712 count=593886208 conv=notrunc,fsync status=none
else
    echo "Using full copy."
    cp --reflink=never "$dest" "backup/models/$f"
fi
touch -r "$dest" "backup/models/$f"
chmod 444 "backup/models/$f"
ln -s "$other" "backup/models/$g"
echo "Hashing model files"
sha256sum -- "$dest" "$other" > backup/original.sha256 &
p=$!
sha256sum -- "$src" "$(readlink -f "backup/models/$f")" > backup/snapshots.sha256
wait "$p"
test "$(awk 'NR==1{print $1}' backup/original.sha256)" = "$(awk 'NR==2{print $1}' backup/snapshots.sha256)"
test "$(awk 'NR==1{print $1}' backup/original.sha256)" != "$(awk 'NR==1{print $1}' backup/snapshots.sha256)"
stat -c '%n %s %Y %i %h' "$src" "$dest" "$other" | cmp - backup/before.stat
(cd backup; find bin 7de1119-tg-k-scales llama-vision.service.d -type f -print0 |sort -z | xargs -0 sha256sum; sha256sum model.ini llama-vision.service changed-tensors.txt entrypoints.txt original.sha256 snapshots.sha256 before.stat catalog.json) > backup/SHA256SUMS
sync -f backup/
cat backup/original.sha256 backup/snapshots.sha256
date -Iseconds
echo VERIFIED

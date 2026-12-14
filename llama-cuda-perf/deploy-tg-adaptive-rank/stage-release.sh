#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
src=$(realpath ../tg-adaptive-rank)
parent=$HOME/.local/opt/llama.cpp
release="$parent/7de1119-tg-adaptive-rank"
old="$parent/7de1119-tg-k-scales"
if [[ ! -e "$release" ]]; then
  stage=$(mktemp -d "$parent/.tg-adaptive-rank.XXXXXX")
  mkdir -m755 "$stage/bin" "$stage/lib"
  while read -r prog; do
    cmp -- "$old/bin/$prog" "$src/bin/$prog"
    cp -p -- "$src/bin/$prog" "$stage/bin/"
  done <backup/entrypoints.txt
  cp -a -- "$src"/lib/*.so* "$stage/lib/"
  chmod 755 "$stage"
  mv -T -- "$stage" "$release"
fi
test "$(sha256sum "$release/lib/libllama.so.1.1.1"|cut -d' ' -f1)" = 84102b81059c31dc3f9fa9ce341ca7441d52ff552af4f29e39824eae0061770c
diff -qr --no-dereference "$old/bin" "$release/bin"
for file in "$src"/lib/*.so*; do cmp -- "$file" "$release/lib/${file##*/}"; done
env -i HOME=/home/benchmark LANG=C.UTF-8 PATH=/usr/local/cuda-13.0/bin:/usr/bin:/bin ldd "$release/bin/llama-server" > release.ldd
if grep -E '/opt/(llama/lib|MATLAB/)|not found' release.ldd; then exit 1;fi
env -i HOME=/home/benchmark LANG=C.UTF-8 PATH=/usr/local/cuda-13.0/bin:/usr/bin:/bin LLAMA_MOE_CACHE_ADAPTIVE=1 "$release/bin/llama-server" --version
(cd "$release" && find bin lib -type f -print0 | sort -z | xargs -0 sha256sum) > release.sha256
echo "$release"

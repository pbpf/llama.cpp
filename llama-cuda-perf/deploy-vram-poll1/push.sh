#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export GIT_SSH_COMMAND="ssh -o UserKnownHostsFile=$PWD/github.known_hosts -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=12"
cd ../llama.cpp-qwen4-1660ti
ref=refs/heads/qwen4-1660ti-poll1
test "$(git symbolic-ref HEAD)" = "$ref"
test "$(git remote get-url --push origin)" = git@github.com:pbpf/llama.cpp.git
git diff 7de1119 --check
test -z "$(git status --porcelain)"
git push "$@" origin "HEAD:$ref"
if [[ $# == 0 ]];then
   actual=$(git ls-remote git@github.com:pbpf/llama.cpp.git "$ref"|cut -f1)
   test "$(git rev-parse HEAD)" = "$actual"
   echo "Verified $actual"
fi

#!/usr/bin/env bash
# Production-shaped end-to-end speed: KV allocated for the full context, short sequence.
# usage: CTX=131072 NCMOE=99 speed-server.sh <bin> <extra args...>
set -uo pipefail
unset LD_LIBRARY_PATH
BIN=$1; shift
PORT=${PORT:-34567}
CTX=${CTX:-131072}
NCMOE=${NCMOE:-99}
THREADS=${THREADS:-8}
M=${MODEL:-/opt/llama/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}
LOG=/tmp/srv-$PORT.log

(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 250 > /tmp/vram-srv.log & echo $! > /tmp/vram-srv.pid)

"$BIN" -m "$M" -t "$THREADS" -ngl 99 -ncmoe "$NCMOE" -fa on -ctk q8_0 -ctv q8_0 -c "$CTX" \
       --port "$PORT" --host 127.0.0.1 --no-webui "$@" > "$LOG" 2>&1 &
spid=$!
ok=0
for i in $(seq 1 180); do curl -sf --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }; sleep 1; done
if [ "$ok" != 1 ]; then
  echo "SERVER_FAILED"; grep -iE "error|failed|oom" "$LOG" | tail -5
  kill -9 $spid 2>/dev/null; kill $(cat /tmp/vram-srv.pid) 2>/dev/null; exit 1
fi

curl -s --max-time 900 "http://127.0.0.1:$PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' -d @"${BODY:-/tmp/body.json}" > /tmp/resp.json
python3 - <<'PY'
import json
d=json.load(open('/tmp/resp.json'))
t=d.get('timings',{})
print("tg=%.2f pp=%.1f prompt_n=%s draft=%s acc=%s" % (t.get('predicted_per_second',0), t.get('prompt_per_second',0),
      t.get('prompt_n'), t.get('draft_n'), t.get('draft_n_accepted')))
PY
kill $spid 2>/dev/null; wait $spid 2>/dev/null
kill $(cat /tmp/vram-srv.pid) 2>/dev/null
echo "vram_peak=$(sort -n /tmp/vram-srv.log | tail -1) MiB"
grep -o "draft acceptance = [0-9.]*" "$LOG" | tail -1

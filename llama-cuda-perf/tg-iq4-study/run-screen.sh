#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
python3 - "$@" <<'PY'
import json
import subprocess
import sys
import time
from urllib.request import ProxyHandler, Request, build_opener

name = "Qwen4-35B-A3B-text-think"
opener = build_opener(ProxyHandler({}))

def request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    conn = Request("http://127.0.0.1:8081/" + path, data, {"Content-Type": "application/json"})
    with opener.open(conn, timeout=3) as res:
        return json.load(res)
models = request("v1/models")["data"]
active = [m for m in models if m["status"]["value"] != "unloaded"]
if active:
    if len(sys.argv) != 2 or len(active) != 1 or active[0]["id"] != name or active[0]["status"]["value"] != "loaded":
        raise SystemExit("Production has a model loaded.")
    port = sys.argv[1]
    args = active[0]["status"]["args"]
    if args[args.index("--port") + 1] != port:
        raise SystemExit("Production has reloaded the model since the diagnostic.")
    journal = subprocess.check_output(["journalctl", "--user", "-u", "llama-vision.service", "--since",
                                       "2026-12-11 02:52:55", "-o", "cat", "--no-pager"], text=True)
    if any("[" + port + "]" in line and "processing task" in line for line in journal.splitlines()):
        raise SystemExit("Production has used the diagnostic instance.")
    if any(s["is_processing"] for s in request("slots?model=" + name)):
        raise SystemExit("Production is processing requests.")
    request("models/unload", {"model":name})
    print("Released the diagnostic model instance.", flush=True)
    for _ in range(60):
        if all(m["status"]["value"] == "unloaded" for m in request("v1/models")["data"]):
            mem = subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"], text=True)
            if int(mem.strip()) < 300:
                break
        time.sleep(0.25)
    else:
        raise SystemExit("GPU did not become idle.")
PY
flags=(--no-spec --q8-rows 8 --skip-gpu-misses --compact-cpu-ids --fuse-cpu-experts --expert-threads 6 --prefetch-expert-rows 8 --overlap-shared --cases copy original sampling --n-predict 192)
run() {
  python3 "$root/results/benchmark.py" "tg-iq4-screen-$1" "$root/$2/bin/llama-server" "${flags[@]}"
}
run A1 tg-shared
run C1 tg-iq4-control
run B1 tg-iq4-blend
run B2 tg-iq4-blend
run C2 tg-iq4-control
run A2 tg-shared

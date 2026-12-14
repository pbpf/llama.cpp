#!/usr/bin/env python3
import gzip
import json
import os
from pathlib import Path
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

port, router_pid, release = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]).resolve()
endpoint = f"http://127.0.0.1:{port}"
model = "Qwen4-35B-A3B-text-think"
opener = build_opener(ProxyHandler({}))
known_models = {model, "Gemma4-E4B-qat-image", "Gemma4-E4B-uncensored", "Qwen3.5-0.8B-image"}


def get_json(path, body=None, timeout=10):
    data = None if body is None else json.dumps(body).encode()
    request = Request(endpoint + path, data, {"Content-Type": "application/json"})
    with opener.open(request, timeout=timeout) as response:
        return json.load(response)


def check_preset(entry):
    args = entry["status"]["args"]
    expected = {
        "--ctx-size": "131072", "--cache-type-k": "q8_0", "--cache-type-v": "q8_0",
        "--threads": "8", "--parallel": "1", "--moe-cache-mib": "896",
        "--moe-cache-cpu-share": "0.9", "--spec-type": "none",
        "--batch-size": "2048", "--ubatch-size": "512",
    }
    for flag, value in expected.items():
        if flag not in args or args[args.index(flag) + 1] != value:
            raise RuntimeError(f"{flag} expected {value}, got {args}")
    for flag in ("--kv-unified", "--backend-sampling", "--cpu-moe"):
        if flag not in args:
            raise RuntimeError(f"{flag} missing from {args}")
    return args


def audit_process(pid):
    proc = Path(f"/proc/{pid}")
    if (proc / "exe").resolve() != release / "bin/llama-server":
        raise RuntimeError(f"unexpected executable for process {pid}")
    maps = (proc / "maps").read_text()
    if "/opt/llama/lib/" in maps or "/opt/MATLAB/" in maps:
        raise RuntimeError(f"foreign model or CUDA library loaded by {pid}")
    if not any(str(release / "lib/libggml-cuda") in line for line in maps.splitlines()):
        raise RuntimeError(f"installed CUDA backend missing from {pid}")
    if not any("/usr/local/cuda-13.0/" in line and "/libcudart" in line for line in maps.splitlines()):
        raise RuntimeError(f"system CUDA runtime missing from {pid}")
    cpus = sorted(os.sched_getaffinity(pid))
    if len(cpus) < 8:
        raise RuntimeError(f"process {pid} has only these CPUs: {cpus}")
    return cpus


for attempt in range(80):
    try:
        if get_json("/health", timeout=1).get("status") == "ok":
            break
    except (URLError, TimeoutError):
        time.sleep(0.25)
else:
    raise RuntimeError("router did not become healthy")

web = Request(endpoint + "/", headers={"Accept": "text/html", "Accept-Encoding": "gzip"})
with opener.open(web, timeout=10) as response:
    html = response.read()
    if response.headers.get("Content-Encoding") == "gzip":
        html = gzip.decompress(html)
    if response.headers.get_content_type() != "text/html" or b"<script" not in html:
        raise RuntimeError("router did not serve the embedded Web UI")

catalog = get_json("/v1/models")["data"]
if {entry["id"] for entry in catalog} != known_models:
    raise RuntimeError("registered model set changed")
check_preset(next(entry for entry in catalog if entry["id"] == model))
parents_cpus = audit_process(router_pid)

body = json.loads((Path(__file__).resolve().parent.parent / "prompt-sampling.json").read_text())
body.update(cache_prompt=False, ignore_eos=True)
response = get_json("/v1/chat/completions", body, timeout=120)
timings = response["timings"]
if timings["predicted_n"] != body["max_tokens"]:
    raise RuntimeError(f"incomplete generation: {timings}")
catalog = get_json("/v1/models")["data"]
entry = next(entry for entry in catalog if entry["id"] == model)
args = check_preset(entry)
if entry["status"]["value"] != "loaded":
    raise RuntimeError(f"unexpected model state: {entry['status']['value']}")

children = set()
for task in Path(f"/proc/{router_pid}/task").iterdir():
    try:
        children.update(int(pid) for pid in (task / "children").read_text().split())
    except FileNotFoundError:
        continue
workers = [pid for pid in children if Path(f"/proc/{pid}/exe").resolve() == release / "bin/llama-server"]
if len(workers) != 1:
    raise RuntimeError(f"expected one inference process, found {workers}")
worker_cpus = audit_process(workers[0])

print(json.dumps({
    "endpoint": endpoint, "web_ui": "ok", "registered_models": sorted(known_models),
    "model": model, "status": entry["status"]["value"], "timings": timings,
    "router_pid": router_pid, "router_cpus": parents_cpus,
    "worker_pid": workers[0], "worker_cpus": worker_cpus, "effective_args": args,
}, indent=2, ensure_ascii=False))

from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from urllib.parse import urlencode
from urllib.request import Request

stage = Path(__file__).resolve().parent
results = stage.parent / "results"
sys.path.insert(0, str(results))
import benchmark as bench

port = 8081
router_pid = int(sys.argv[1])
binary = Path(sys.argv[2]) / "bin/llama-server"
env = dict(line.removeprefix("Environment=").split("=", 1)
           for line in (stage / "backup/50-tg-shared.conf").read_text().splitlines()
           if line.startswith("Environment="))

def audit(pid):
    proc = Path(f"/proc/{pid}")
    assert (proc / "exe").resolve() == binary, f"unexpected executable at {pid}"
    environment = proc.joinpath("environ").read_bytes().split(b"\0")
    assert all(f"{key}={value}".encode() in environment for key, value in env.items())
    libraries = bench.verify_libraries(SimpleNamespace(pid=pid), binary)
    cpu_lib = next(Path(lib) for lib in libraries if Path(lib).name.startswith("libggml-cpu.so."))
    assert sha256(cpu_lib.read_bytes()).hexdigest() == "6e42e17d15e912c36fe49fe60256bcc3aa3a8f722afcc9c4a551f4c0091e6de6"
    assert any("/usr/local/cuda-13.0/" in lib and "/libcudart" in lib for lib in libraries)
    return libraries

modelset = {"Gemma4-E4B-qat-image", "Gemma4-E4B-uncensored", "Qwen3.5-0.8B-image", bench.ALIAS}
catalog = bench.request(port, "v1/models")["data"]
assert {m["id"] for m in catalog} == modelset
args = next(m["status"]["args"] for m in catalog if m["id"] == bench.ALIAS)
assert Path(args[0]) == binary
for setting, value in (("--ctx-size", "131072"), ("--moe-cache-mib", "896"),
                       ("--moe-cache-cpu-share", "0.9"), ("--cache-type-k", "q8_0"),
                       ("--cache-type-v", "q8_0"), ("--spec-type", "none"),
                       ("--parallel", "1"), ("--batch-size", "2048"), ("--ubatch-size", "512"),
                       ("--threads", "8")):
    assert args[args.index(setting) + 1] == value, setting
assert all(x in args for x in ("--backend-sampling", "--kv-unified", "--cpu-moe"))
assert bench.request(port, "health")["status"] == "ok"
req = Request(f"http://127.0.0.1:{port}/", headers={"Accept": "text/html", "Accept-Encoding": "gzip"})
with bench.OPENER.open(req, timeout=5) as page:
    assert page.status == 200 and page.headers.get_content_type() == "text/html"
router_libs = audit(router_pid)

bench.request(port, "completion", {"model": bench.ALIAS, "prompt": "Count to eight using short words.",
                                  "n_predict": 16, "temperature": 0, "cache_prompt": False, "ignore_eos": True},
              timeout=90)

children = set()
for task in Path(f"/proc/{router_pid}/task").iterdir():
    try:
        children.update(int(pid) for pid in (task / "children").read_text().split())
    except FileNotFoundError:
        continue
workers = [pid for pid in children if Path(f"/proc/{pid}/exe").resolve() == binary]
assert len(workers) == 1, workers
worker_libs = audit(workers[0])

with (results / "benchmarks.jsonl").open() as log:
    refs = {row["case"]: row for row in map(json.loads, log) if row["label"] == "tg-k-scales-B1"}
checks = []
for case in ("copy", "original", "sampling"):
    current = bench.measure(port, case, 192)
    ref = refs[case]
    assert current["timings"]["prompt_n"] == ref["timings"]["prompt_n"]
    assert current["output_sha256"] == ref["output_sha256"], f"output hash mismatch on {case}"
    current["reference_sha256"] = ref["output_sha256"]
    checks.append(current)

data = {"router_pid": router_pid, "worker_pid": workers[0], "binary": str(binary),
        "effective_args": args, "tuning_environment": env, "checks": checks,
        "router_libraries": router_libs, "worker_libraries": worker_libs,
        "models": sorted(modelset), "web_ui": "ok"}
model_query = urlencode({"model": bench.ALIAS})
catalog = bench.request(port, "v1/models")["data"]
active = [m["id"] for m in catalog if m["status"]["value"] != "unloaded"]
if active == [bench.ALIAS]:
    slots = bench.request(port, f"slots?{model_query}")
    if slots and all(not s["is_processing"] for s in slots):
        bench.request(port, "models/unload", {"model": bench.ALIAS})
        for _ in range(60):
            catalog = bench.request(port, "v1/models")["data"]
            if all(m["status"]["value"] == "unloaded" for m in catalog):
                break
            time.sleep(0.25)
data["final_model_status"] = {m["id"]: m["status"]["value"] for m in catalog}
data["health"] = bench.request(port, "health")["status"]
assert data["health"] == "ok"
(stage / "verify-production.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
for row in checks:
    t = row["timings"]
    print(f"{row['case']} PP {t['prompt_per_second']:.2f}, TG {t['predicted_per_second']:.2f}, output hash matches")

"""Verify the installed router and run the four Qwen4 benchmark requests."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from urllib.parse import urlencode
from urllib.request import Request

stage = Path(__file__).resolve().parent
lab = stage.parent
sys.path.insert(0, str(lab / "results"))
import benchmark as bench

port = 8081
pid = int(sys.argv[1])
binary = Path("/opt/llama/bin/llama-server").resolve()
configuration = dict(
    line.removeprefix("Environment=").split("=", 1)
    for file in (stage / "backup/50-tg-shared.conf", stage / "60-tg-direct-dma.conf")
    for line in file.read_text().splitlines()
    if line.startswith("Environment=")
)

def audit(proc_id):
    proc = Path(f"/proc/{proc_id}")
    assert (proc / "exe").resolve() == binary, f"unexpected executable for {proc_id}"
    actual = set((proc / "environ").read_bytes().split(b"\0"))
    assert all(f"{k}={v}".encode() in actual for k, v in configuration.items()), proc_id
    libraries = bench.verify_libraries(SimpleNamespace(pid=proc_id), binary)
    assert any("/usr/local/cuda-13.0/" in lib and "/libcudart" in lib for lib in libraries)
    for pattern in ("libggml-cpu.so.", "libggml-cuda.so."):
        installed = next(Path(lib) for lib in libraries if Path(lib).name.startswith(pattern))
        reference = lab / "tg-k-scales/lib" / installed.name
        assert sha256(installed.read_bytes()).digest() == sha256(reference.read_bytes()).digest()
    return libraries

def status():
    return bench.request(port, "v1/models", timeout=5)["data"]

def verify_catalog(catalog):
    expected = json.loads((stage / "backup/catalog.json").read_text())["data"]
    assert {row["id"] for row in catalog} == {row["id"] for row in expected}
    old = {row["id"]: row["status"]["args"] for row in expected}
    for row in catalog:
        before = old[row["id"]].copy()
        after = row["status"]["args"].copy()
        # The router chooses a fresh port for each worker at startup.
        for args in (before, after):
            args[args.index("--port") + 1] = ""
        assert before == after, row["id"]

def warmup():
    return bench.request(port, "completion", {
        "model": bench.ALIAS, "prompt": "Count to eight using short words.",
        "n_predict": 16, "temperature": 0, "cache_prompt": False, "ignore_eos": True,
    }, timeout=90)

def unload_if_idle():
    catalog = status()
    active = [row["id"] for row in catalog if row["status"]["value"] != "unloaded"]
    if active == [bench.ALIAS]:
        slots = bench.request(port, f"slots?{urlencode({'model': bench.ALIAS})}", timeout=5)
        if slots and all(not slot["is_processing"] for slot in slots):
            bench.request(port, "models/unload", {"model": bench.ALIAS}, timeout=15)
            for _ in range(60):
                catalog = status()
                if all(row["status"]["value"] == "unloaded" for row in catalog):
                    break
                time.sleep(0.25)
    return catalog

with (lab / "results/benchmarks.jsonl").open() as logfile:
    references = {
        row["case"]: row for row in map(json.loads, logfile)
        if row["label"] in {"tg-verify-1-B", "tg-verify-long-B"}
    }

verify_catalog(status())
assert bench.request(port, "health", timeout=5)["status"] == "ok"
page = Request(f"http://127.0.0.1:{port}/", headers={"Accept": "text/html", "Accept-Encoding": "gzip"})
with bench.OPENER.open(page, timeout=5) as response:
    assert response.status == 200 and response.headers.get_content_type() == "text/html"
router_libraries = audit(pid)

checks = []
warmup()
for case in ("copy", "original", "sampling", "long16384"):
    if case == "long16384":
        # The long A/B started from its own newly loaded model.
        assert all(row["status"]["value"] == "unloaded" for row in unload_if_idle())
        warmup()
        args = next(row["status"]["args"] for row in status() if row["id"] == bench.ALIAS)
        worker_port = int(args[args.index("--port") + 1])
        path, payload = bench.long_case(worker_port, 16384, 192)
    else:
        path, payload = bench.chat_case(case, 192)
    payload["model"] = bench.ALIAS
    response = bench.request(port, path, payload, timeout=140)
    timings = response["timings"]
    ref = references[case]
    assert timings["prompt_n"] == ref["timings"]["prompt_n"], case
    assert timings["predicted_n"] == 192, case
    output = response.get("choices", response.get("content"))
    digest = sha256(json.dumps(output, sort_keys=True).encode()).hexdigest()
    assert digest == ref["output_sha256"], f"{case}: output hash {digest} differs from the reference"
    checks.append({"case": case, "timings": timings, "output_sha256": digest})
    print(f"{case}: PP {timings['prompt_per_second']:.2f}, TG {timings['predicted_per_second']:.2f}, hash matches", flush=True)

children = set()
for task in Path(f"/proc/{pid}/task").iterdir():
    try:
        children.update(int(child) for child in (task / "children").read_text().split())
    except FileNotFoundError:
        continue
worker, = [
    child for child in children
    if Path(f"/proc/{child}/exe").resolve() == binary
]
worker_libraries = audit(worker)

catalog = unload_if_idle()
health = bench.request(port, "health", timeout=5)["status"]
assert health == "ok"
report = {
    "binary": str(binary),
    "router_pid": pid,
    "worker_pid": worker,
    "tuning_environment": configuration,
    "health": health,
    "web_ui": "ok",
    "checks": checks,
    "router_libraries": router_libraries,
    "worker_libraries": worker_libraries,
    "final_model_status": {row["id"]: row["status"]["value"] for row in catalog},
}
(stage / "verify-production.json").write_text(json.dumps(report, indent=2) + "\n")

#!/usr/bin/env python3
"""Measure one Qwen4 preset on one server process at a time."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent
MODEL = "/opt/llama/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
ALIAS = "Qwen4-35B-A3B-text-think"
OPENER = build_opener(ProxyHandler({}))

BASE = [
    "-m", MODEL, "--alias", ALIAS, "--ctx-size", "131072",
    "--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
    "--cpu-moe", "--n-gpu-layers", "all", "--threads", "8",
    "--batch-size", "2048", "--ubatch-size", "512",
    "--cache-reuse", "256", "--cache-ram", "16384",
    "--temp", "0.7", "--top-p", "0.95", "--top-k", "20", "--n-predict", "16384",
    "--parallel", "4", "--kv-unified", "--host", "127.0.0.1", "--no-webui",
]

NGRAM = [
    "--spec-type", "ngram-mod", "--spec-ngram-mod-n-match", "16",
    "--spec-ngram-mod-n-max", "8", "--spec-ngram-mod-n-min", "0",
]


def request(port, path, payload=None, timeout=1800):
    body = None if payload is None else json.dumps(payload).encode()
    query = Request(f"http://127.0.0.1:{port}/{path}", body, {"Content-Type": "application/json"})
    with OPENER.open(query, timeout=timeout) as response:
        return json.load(response)


def port_number():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def clean_environment():
    return {
        "PATH": "/usr/local/cuda-13.0/bin:/usr/bin:/bin",
        "HOME": str(Path.home()),
        "LANG": "C.UTF-8",
    }


def gpu_memory(smi):
    return int(subprocess.check_output(
        [smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).splitlines()[0])


def wait_ready(proc, port):
    deadline = time.monotonic() + 150
    while proc.poll() is None and time.monotonic() < deadline:
        try:
            if request(port, "health", timeout=1).get("status") == "ok":
                return
        except (URLError, TimeoutError):
            time.sleep(0.3)
    raise RuntimeError(f"server not ready (status {proc.poll()})")


def verify_libraries(proc, binary):
    maps = Path(f"/proc/{proc.pid}/maps").read_text()
    if "/opt/MATLAB/" in maps:
        raise RuntimeError("a MATLAB library was loaded")
    libs = sorted({
        line.split()[-1] for line in maps.splitlines()
        if re.search(r"/lib(?:llama|ggml|mtmd|cuda|cublas|cudart)[^/ ]*\.so", line)
    })
    if not libs or not any("/libggml-cuda" in lib for lib in libs):
        raise RuntimeError("CUDA backend absent from library map")
    if binary.parent != Path("/opt/llama/bin"):
        local_libraries = [path for path in libs if re.search(r"/lib(?:llama|ggml|mtmd)", path)]
        if any(not Path(path).is_relative_to(binary.parent.parent) for path in local_libraries):
            raise RuntimeError(f"foreign llama.cpp libraries: {local_libraries}")
        if "/opt/llama/lib/" in maps:
            raise RuntimeError("an installed llama.cpp library was loaded by the new build")
    return libs


def chat_case(name, n_predict):
    path = ROOT / f"prompt-{name}.json"
    body = json.loads(path.read_text())
    if n_predict:
        body["max_tokens"] = n_predict
    body.update(cache_prompt=False, ignore_eos=True)
    return "v1/chat/completions", body


def long_case(port, size, n_predict):
    intro = (
        "Read these telemetry summaries, then explain the most plausible causes of recurring errors. "
        "Organize the explanation into observations, hypotheses, and validation steps.\n\n"
    )
    records = []
    for i in range(size // 18 + 1):
        records.append(
            f"Record {i + 1:04d}: station {(17*i)%97:02d}, sample {(31*i)%997:03d}; "
            f"temperature {9 + (7*i)%44} C, interval {5 + (11*i)%60} ms, "
            f"bias estimate {(29*i)%197 - 98} ppm, rejected observations {(13*i)%21}.\n"
        )
    tail = "\nSummarize the patterns and propose three validation steps.\nAnswer:"
    prefix = request(port, "tokenize", {"content": intro, "add_special": True})["tokens"]
    middle = request(port, "tokenize", {"content": "".join(records)})["tokens"]
    suffix = request(port, "tokenize", {"content": tail})["tokens"]
    tokens = prefix + middle[:size - len(prefix) - len(suffix)] + suffix
    if len(tokens) != size:
        raise RuntimeError(f"expected {size} prompt tokens, got {len(tokens)}")
    return "completion", {
        "prompt": tokens, "n_predict": n_predict or 192, "temperature": 0, "seed": 42,
        "ignore_eos": True, "cache_prompt": False,
    }


def measure(port, name, n_predict):
    if name.startswith("long"):
        path, body = long_case(port, int(name.removeprefix("long")), n_predict)
    else:
        path, body = chat_case(name, n_predict)
    start = time.monotonic()
    response = request(port, path, body)
    elapsed = time.monotonic() - start
    timings = response["timings"]
    expected = body.get("max_tokens", body.get("n_predict"))
    if timings.get("predicted_n") != expected:
        raise RuntimeError(f"unexpected generation length: {timings}")
    if name.startswith("long") and timings.get("prompt_n") != int(name.removeprefix("long")):
        raise RuntimeError(f"unexpected prompt length: {timings}")
    output = response.get("choices", response.get("content"))
    return {
        "case": name, "wall_s": elapsed, "timings": timings,
        "output_sha256": hashlib.sha256(json.dumps(output, sort_keys=True).encode()).hexdigest(),
    }


def run(args):
    binary = Path(args.binary).resolve()
    smi = shutil.which("nvidia-smi")
    if smi is None:
        raise RuntimeError("nvidia-smi was not found")
    extra = json.loads(args.extra)
    port = port_number()
    components = [] if args.no_spec else NGRAM
    command = [str(binary), *BASE, "--port", str(port), *components, *extra]
    log_path = ROOT / f"{args.label}.server.log"
    gpu_log_path = ROOT / f"{args.label}.gpu.log"
    memory_before = gpu_memory(smi)
    with log_path.open("w") as log, gpu_log_path.open("w") as gpu_log:
        start = time.monotonic()
        proc = monitor = None
        try:
            proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=clean_environment())
            monitor = subprocess.Popen(
                [smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "500"],
                stdout=gpu_log, env=clean_environment(),
            )
            wait_ready(proc, port)
            load_time = time.monotonic() - start
            libraries = verify_libraries(proc, binary)
            print(f"{args.label} ready in {load_time:.1f}s, GPU {gpu_memory(smi)} MiB", flush=True)
            request(port, "completion", {
                "prompt": "Count to eight using short words.", "n_predict": 16, "temperature": 0,
                "cache_prompt": False, "ignore_eos": True,
            })
            for rep in range(args.reps):
                for name in args.cases:
                    result = measure(port, name, args.n_predict)
                    gpu_mib = max(
                        (int(line) for line in gpu_log_path.read_text().splitlines() if line.isdecimal()),
                        default=gpu_memory(smi),
                    )
                    result.update(
                        label=args.label, rep=rep + 1, command=command, libraries=libraries,
                        gpu_mib=gpu_mib, gpu_idle_mib=memory_before, load_s=load_time,
                    )
                    with (ROOT / "benchmarks.jsonl").open("a") as out:
                        out.write(json.dumps(result, ensure_ascii=False) + "\n")
                    t = result["timings"]
                    print(
                        f"{args.label} {name} #{rep + 1}: pp{t['prompt_n']} "
                        f"{t['prompt_per_second']:.2f} t/s, tg{t['predicted_n']} "
                        f"{t['predicted_per_second']:.2f} t/s, {result['wall_s']:.2f}s, "
                        f"draft {t.get('draft_n_accepted', 0)}/{t.get('draft_n', 0)}, "
                        f"GPU {result['gpu_mib']} MiB",
                        flush=True,
                    )
        finally:
            for child in (monitor, proc):
                if child is not None and child.poll() is None:
                    child.terminate()
            for child in (monitor, proc):
                if child is not None:
                    try:
                        child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("binary")
    parser.add_argument("--cases", nargs="+", default=["copy", "original"])
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--n-predict", type=int)
    parser.add_argument("--no-spec", action="store_true")
    parser.add_argument("--extra", default="[]")
    run(parser.parse_args())

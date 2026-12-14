#!/usr/bin/env python3
"""Measure one Qwen4 preset on one server process at a time."""
import argparse
import os
import hashlib
import json
from pathlib import Path
import re
import shutil
import socket
import subprocess
from threading import Event, Thread
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent
MODEL = "/opt/llama/lib/llama.cpp/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
MODEL = os.getenv("PRIVATE_FIRST_SHARD", MODEL)
ALIAS = "Qwen4-35B-A3B-text-think"
OPENER = build_opener(ProxyHandler({}))

BASE = [
    "-m", MODEL, "--alias", ALIAS, "--ctx-size", "131072",
    "--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
    "--cpu-moe", "--n-gpu-layers", "all", "--threads", "8",
    "--batch-size", "2048", "--ubatch-size", "512",
    "--cache-reuse", "256", "--cache-ram", "16384",
    "--temp", "0.7", "--top-p", "0.95", "--top-k", "20", "--n-predict", "16384",
    "--parallel", "1", "--kv-unified", "--host", "127.0.0.1", "--no-webui",
    "--moe-cache-mib", "896", "--moe-cache-cpu-share", "0.9", "--backend-sampling",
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


def production_is_idle():
    catalog = request(8081, "v1/models", timeout=2)["data"]
    return all(entry["status"]["value"] == "unloaded" for entry in catalog)


def watch_production(server, done):
    while not done.wait(0.3):
        try:
            busy = not production_is_idle()
        except (OSError, ValueError, KeyError):
            continue
        if busy:
            print("Production has requested a GPU model, ending this test.", flush=True)
            server.terminate()
            return


def wait_ready(proc, port):
    deadline = time.monotonic() + 520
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
        if any("/opt/llama/lib/" in line and not line.endswith(".gguf") for line in maps.splitlines()):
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
    assert timings['cache_n']==0 and timings.get('draft_n',0)==0
    assert timings["prompt_n"]=={"copy":440,"original":69,"sampling":69,"long16384":16384}[name]
    output = response.get("choices", response.get("content"))
    return {
        "case": name, "wall_s": elapsed, "timings": timings,
        "input_sha256":hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest(),
        "case_start":start,"case_end":start+elapsed,
        "output_sha256": hashlib.sha256(json.dumps(output, sort_keys=True).encode()).hexdigest(),
    }


def run(args):
    binary = Path(args.binary).resolve()
    smi = shutil.which("nvidia-smi")
    if smi is None:
        raise RuntimeError("nvidia-smi was not found")
    extra = json.loads(args.extra)
    port = port_number()
    components = ["--spec-type", "none"] if args.no_spec else ["--spec-type","draft-mtp","--spec-draft-n-max","1"]
    if args.mtp:
        components = ["--spec-type","draft-mtp","--spec-draft-n-max",str(args.mtp)]
    base = BASE.copy()
    assert args.expert_threads in range(6,13)
    base[base.index("--threads")+1]=str(args.expert_threads)
    assert "IQ4_XS-" in MODEL
    assert 896 <= args.cache_budget <= 1324
    base[base.index("--moe-cache-mib")+1]=str(args.cache_budget)
    if args.cpu_share is not None:
        base[base.index("--moe-cache-cpu-share") + 1] = str(args.cpu_share)
    command = [str(binary), *base, "--port", str(port), *components, *extra]
    log_path = ROOT / f"{args.label}.server.log"
    gpu_log_path = ROOT / f"{args.label}.gpu.log"
    memory_before = gpu_memory(smi)
    need=5415-39+args.cache_budget-896+int(os.environ["LLAMA_MOE_PREFETCH_MIB"])-32
    free=int(subprocess.check_output([smi,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
    if memory_before>110 or free-need<55 or not production_is_idle():
        raise RuntimeError("the GPU must be idle before starting a benchmark")
    done = Event()
    team_label = args.label.split('-')[0]
    tile = {"sixtile8":8, "sixtile24":24, "sixtile32":32, "sixtile48":48}.get(team_label)
    environment = clean_environment()
    if tile:
        environment["GGML_CUDA_EXPERT_TILE"] = str(tile)
    for name in ("TG_POLICY", "TG_STATS", "TG_FIXED_INPUT", "LLAMA_MOE_CACHE_ADAPTIVE", "LLAMA_VRAM_DIAG", "LLAMA_VRAM_TEST", "GGML_CUDA_POOL_DEBUG", "GGML_COMPACT_INDEXER", "LLAMA_MOE_PREFETCH_MIB"):
        if name in os.environ:
            environment[name] = os.environ[name]
    if "VRAM_SPIN" in os.environ:
        environment["GOMP_SPINCOUNT"] = str(int(os.environ["VRAM_SPIN"]))
    if os.getenv("TG_TAPE") or "TG_FIXED_INPUT" in environment:
        environment["LD_PRELOAD"] = str(ROOT / "sample-tape.so")
        environment["TG_ACTUAL_SAMPLES"] = str(ROOT / (args.label + ".tokens"))
    (ROOT / (args.label+".settings.json")).write_text(json.dumps(dict(command=command,env=environment),indent=2))
    if args.q8_rows is not None:
        environment["GGML_CUDA_TU116_Q8_ROWS"] = str(args.q8_rows)
    if args.q8_reuse is not None:
        environment["GGML_CUDA_TU116_Q8_REUSE"] = str(args.q8_reuse)
    if args.admission_crf is not None:
        environment["LLAMA_MOE_CACHE_ADMISSION_CRF"] = str(args.admission_crf)
    if args.offload_min_batch is not None:
        environment["GGML_OP_OFFLOAD_MIN_BATCH"] = str(args.offload_min_batch)
    if args.skip_gpu_misses:
        environment["LLAMA_MOE_CACHE_SKIP_GPU_MISSES"] = "1"
    if args.compact_cpu_ids:
        environment["LLAMA_MOE_CACHE_COMPACT_CPU_IDS"] = "1"
    if args.fuse_cpu_experts:
        environment["GGML_CPU_FUSE_SINGLE_TOKEN_EXPERTS"] = "1"
    if args.expert_threads is not None:
        environment["GGML_CPU_SINGLE_TOKEN_EXPERT_THREADS"] = str(args.expert_threads)
    if args.route_trace:
        environment["LLAMA_MOE_CACHE_TRACE"] = str((ROOT / f"{args.label}.routes").resolve())
    if args.pin_decode:
        environment["LLAMA_MOE_CACHE_PINNED_DECODE"] = "1"
    if args.register_host:
        environment["GGML_CUDA_REGISTER_HOST"] = "1"
    if args.cuda_graph_opt:
        environment["GGML_CUDA_GRAPH_OPT"] = "1"
    if args.prefetch_expert_rows is not None:
        environment["GGML_CPU_EXPERT_PREFETCH_ROWS"] = str(args.prefetch_expert_rows)
    if args.prefetch_expert_locality is not None:
        environment["GGML_CPU_EXPERT_PREFETCH_LOCALITY"] = str(args.prefetch_expert_locality)
    if args.prefetch_expert_stride is not None:
        environment["GGML_CPU_EXPERT_PREFETCH_STRIDE"] = str(args.prefetch_expert_stride)
    if args.expert_row_tuning is not None:
        environment["GGML_CPU_EXPERT_ROW_TUNING"] = str(args.expert_row_tuning)
    if args.overlap_shared:
        environment["LLAMA_MOE_CACHE_OVERLAP_SHARED"] = "1"
    if args.measure_expert_dots:
        environment["LD_PRELOAD"] = str((ROOT.parent / "tools/expert-dot-stats.so").resolve())
    if args.q5_pair:
        environment["GGML_CPU_Q5_K_PAIR"] = "1"
    if args.q4_pair:
        environment["GGML_CPU_Q4_K_PAIR"] = "1"
    if args.stage_expert_output:
        environment["GGML_SCHED_STAGE_EXPERT_OUTPUT"] = "1"
    if args.ordered_cache_copy:
        environment["GGML_SCHED_ORDERED_CACHE_COPY"] = "1"
    if args.cpu_weight_pages:
        environment["LLAMA_MOE_CPU_WEIGHT_PAGES"] = args.cpu_weight_pages
    if args.cpu_repack_q4:
        environment["LLAMA_MOE_CPU_REPACK_Q4"] = "1"
    if args.private_expert_q8:
        environment["GGML_CPU_EXPERT_PRIVATE_Q8_MAX_K"] = str(args.private_expert_q8)
    if args.early_moe_cpu:
        environment["GGML_SCHED_EARLY_MOE_CPU"] = {"all": "1", "uploads": "2", "no-uploads": "3"}[args.early_moe_cpu]
    with log_path.open("w") as log, gpu_log_path.open("w") as gpu_log:
        start = time.monotonic()
        proc = monitor = None
        try:
            proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
            Thread(target=watch_production, args=(proc, done), daemon=True).start()
            monitor = subprocess.Popen(
                [smi, "--query-gpu=memory.used,clocks.sm,clocks.mem,temperature.gpu,pstate",
                 "--format=csv,noheader,nounits", "-lms", "200"],
                stdout=gpu_log, env=clean_environment(),
            )
            wait_ready(proc, port)
            load_time = time.monotonic() - start
            libraries = verify_libraries(proc, binary)
            procdir=Path(f"/proc/{proc.pid}")
            env=dict(x.split("=",1) for x in procdir.joinpath("environ").read_text().strip("\0").split("\0") if "=" in x)
            cmd=procdir.joinpath("cmdline").read_text().strip("\0").split("\0")
            maps=procdir.joinpath("maps").read_text()
            weights=sorted(set(s.split()[-1] for s in maps.splitlines() if s.endswith(".gguf")))
            assert cmd==command and env==environment
            assert weights==[MODEL,MODEL.replace("00001-of-00002","00002-of-00002")],weights
            reference=json.loads(Path("reference.json").read_text())
            re_env=reference["env"].copy()
            if tile:
                re_env["GGML_CUDA_EXPERT_TILE"] = str(tile)
            re_env["GGML_CPU_SINGLE_TOKEN_EXPERT_THREADS"]=str(args.expert_threads)
            re_env["LLAMA_MOE_PREFETCH_MIB"]=str(os.environ["LLAMA_MOE_PREFETCH_MIB"])
            if args.route_trace:
                re_env["LLAMA_MOE_CACHE_TRACE"]=str((ROOT/(args.label+".routes")).resolve())
            if os.getenv("TG_TAPE") or os.getenv("TG_FIXED_INPUT"):
                if os.getenv("TG_FIXED_INPUT"):re_env["TG_FIXED_INPUT"]=os.environ["TG_FIXED_INPUT"]
                re_env["LD_PRELOAD"]=str(ROOT/"sample-tape.so")
                re_env["TG_ACTUAL_SAMPLES"]=str(ROOT/(args.label+".tokens"))
            assert env==re_env,(env,re_env)
            assert set(libraries)==set(str((binary.parent.parent/'lib'/Path(a).name).resolve()) if a.startswith('/opt/llama/lib/') else a for a in reference["libs"]),libraries
            chk=reference['command']+["--jinja","--reasoning","on"]
            chk[0]=str(binary)
            chk[chk.index("--threads")+1]=str(args.expert_threads)
            for opt in ["--moe-cache-mib","-m","--port"]:
                chk[chk.index(opt)+1]=cmd[cmd.index(opt)+1]
            assert chk==cmd
            assert cmd[cmd.index("--moe-cache-mib")+1]==args.label.split('-')[1]
            assert procdir.exists() and production_is_idle()

            (ROOT / (args.label+".runtime.json")).write_text(json.dumps(dict(pid=proc.pid,command=cmd,env=env,libs=libraries,weights=weights),indent=2))
            print(f"{args.label} ready in {load_time:.1f}s, GPU {gpu_memory(smi)} MiB", flush=True)
            request(port, "completion", {
                "prompt": "Count to eight using short words.", "n_predict": 16, "temperature": 0,
                "cache_prompt": False, "ignore_eos": True,
            })
            host_pages = None
            if args.measure_host_pages or args.cpu_weight_pages:
                fields = {"Rss", "Anonymous", "AnonHugePages", "FilePmdMapped", "Locked"}
                host_pages = {}
                for line in Path(f"/proc/{proc.pid}/smaps_rollup").read_text().splitlines():
                    name, _, value = line.partition(":")
                    if name in fields:
                        host_pages[name] = int(value.split()[0])
                print(f"{args.label} host pages (KiB): {json.dumps(host_pages)}", flush=True)
            for rep in range(args.reps):
                for name in args.cases:
                    result = measure(port, name, args.n_predict)
                    gpu_mib = max(
                        (int(mem) for line in gpu_log_path.read_text().splitlines()
                         if (mem := line.split(",", 1)[0].strip()).isdecimal()),
                        default=gpu_memory(smi),
                    )
                    result.update(
                        label=args.label, rep=rep + 1, command=command, libraries=libraries,
                        gpu_mib=gpu_mib, gpu_idle_mib=memory_before, load_s=load_time,
                        q8_rows=args.q8_rows,
                        q8_reuse=args.q8_reuse,
                        admission_crf=args.admission_crf,
                        offload_min_batch=args.offload_min_batch,
                        skip_gpu_misses=args.skip_gpu_misses,
                        compact_cpu_ids=args.compact_cpu_ids,
                        fuse_cpu_experts=args.fuse_cpu_experts,
                        expert_threads=args.expert_threads,
                        pin_decode=args.pin_decode,
                        register_host=args.register_host,
                        cuda_graph_opt=args.cuda_graph_opt,
                        prefetch_expert_rows=args.prefetch_expert_rows,
                        prefetch_expert_locality=args.prefetch_expert_locality,
                        prefetch_expert_stride=args.prefetch_expert_stride,
                        expert_row_tuning=args.expert_row_tuning,
                        overlap_shared=args.overlap_shared,
                        measure_expert_dots=args.measure_expert_dots,
                        q5_pair=args.q5_pair,
                        q4_pair=args.q4_pair,
                        stage_expert_output=args.stage_expert_output,
                        ordered_cache_copy=args.ordered_cache_copy,
                        host_pages_kib=host_pages,
                        cpu_weight_page_mode=args.cpu_weight_pages,
                        cpu_repack_q4=args.cpu_repack_q4,
                        private_expert_q8=args.private_expert_q8,
                        early_moe_cpu=args.early_moe_cpu,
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
            done.set()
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
    parser.add_argument("--cache-budget",type=int,required=True)
    parser.add_argument("--cases", nargs="+", default=["copy", "original"])
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--n-predict", type=int)
    parser.add_argument("--no-spec", action="store_true")
    parser.add_argument("--mtp",type=int,default=0)
    parser.add_argument("--extra", default="[]")
    parser.add_argument("--q8-rows", type=int, choices=(0, 4, 8))
    parser.add_argument("--q8-reuse", type=int, choices=(0, 1, 4, 8))
    parser.add_argument("--admission-crf", type=float)
    parser.add_argument("--offload-min-batch", type=int)
    parser.add_argument("--skip-gpu-misses", action="store_true")
    parser.add_argument("--compact-cpu-ids", action="store_true")
    parser.add_argument("--fuse-cpu-experts", action="store_true")
    parser.add_argument("--expert-threads", type=int)
    parser.add_argument("--route-trace", action="store_true")
    parser.add_argument("--pin-decode", action="store_true")
    parser.add_argument("--register-host", action="store_true")
    parser.add_argument("--cuda-graph-opt", action="store_true")
    parser.add_argument("--cpu-share", type=float)
    parser.add_argument("--prefetch-expert-rows", type=int)
    parser.add_argument("--prefetch-expert-locality", type=int, choices=(1, 2, 3))
    parser.add_argument("--prefetch-expert-stride", type=int, choices=(64, 128))
    parser.add_argument("--expert-row-tuning", type=int, choices=(0, 1, 2))
    parser.add_argument("--overlap-shared", action="store_true")
    parser.add_argument("--measure-expert-dots", action="store_true")
    parser.add_argument("--q5-pair", action="store_true")
    parser.add_argument("--q4-pair", action="store_true")
    parser.add_argument("--stage-expert-output", action="store_true")
    parser.add_argument("--ordered-cache-copy", action="store_true")
    parser.add_argument("--measure-host-pages", action="store_true")
    parser.add_argument("--cpu-weight-pages", choices=("2m", "4k"))
    parser.add_argument("--cpu-repack-q4", action="store_true")
    parser.add_argument("--private-expert-q8", type=int, choices=(512, 2048))
    parser.add_argument("--early-moe-cpu", nargs="?", const="all", choices=("all", "uploads", "no-uploads"))
    args=parser.parse_args()
    LABEL=args.label
    run(args)

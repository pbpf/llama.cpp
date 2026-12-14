#!/usr/bin/env python3
"""Mark the inference phases of the existing benchmark prompts in Nsight Systems."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
from urllib.request import Request

import benchmark as bench

ROOT = Path(__file__).resolve().parent
MARKERS = ctypes.CDLL(str(ROOT.parent / "tools/markers.so"))
MARKERS.qwen4_range_push.argtypes = [ctypes.c_char_p]
MARKERS.qwen4_range_push.restype = None
MARKERS.qwen4_range_pop.argtypes = []
MARKERS.qwen4_range_pop.restype = None


def mark(name):
    MARKERS.qwen4_range_push(name.encode())


def token_chunk(event, chat):
    if chat:
        choices = event.get("choices", [])
        if not choices:
            return False
        delta = choices[0].get("delta", {})
        return bool(delta.get("content") or delta.get("reasoning_content"))
    return bool(event.get("content") or event.get("tokens"))


def trace_request(port, name, generated):
    chat = not name.startswith("long")
    if chat:
        path, body = bench.chat_case(name, generated)
    else:
        path, body = bench.long_case(port, int(name.removeprefix("long")), generated)
    body["stream"] = True
    request = Request(
        f"http://127.0.0.1:{port}/{path}",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    mark(f"PP {name}")
    timings = None
    decode = False
    try:
        with bench.OPENER.open(request, timeout=1200) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                event = json.loads(payload)
                if not decode and token_chunk(event, chat):
                    MARKERS.qwen4_range_pop()
                    mark(f"TG {name}")
                    decode = True
                timings = event.get("timings", timings)
    finally:
        MARKERS.qwen4_range_pop()
    if not decode or timings is None or timings["predicted_n"] != generated:
        raise RuntimeError(f"capture had no complete decode phase: {timings}")
    if not chat and timings["prompt_n"] != int(name.removeprefix("long")):
        raise RuntimeError(f"unexpected long prompt size: {timings}")
    return timings


def run(args):
    binary = Path(args.binary).resolve()
    smi = shutil.which("nvidia-smi")
    if not smi or bench.gpu_memory(smi) > 300 or not bench.production_is_idle():
        raise RuntimeError("the GPU must be idle before starting a profiling process")
    port = bench.port_number()
    active=json.loads(Path("../iq4-policy/six-1280-32-guard.runtime.json").read_text())
    command=active["command"]
    command[0]=str(binary)
    command[command.index("--port")+1]=str(port)
    with (ROOT / f"{args.output}.server.log").open("w") as log:
        environment = os.environ.copy()
        environment.update({k:v for k,v in active["env"].items() if k.startswith(("LLAMA_", "GGML_"))})
        if args.q8_rows is not None:
            environment["GGML_CUDA_TU116_Q8_ROWS"] = str(args.q8_rows)
        if args.admission_crf is not None:
            environment["LLAMA_MOE_CACHE_ADMISSION_CRF"] = str(args.admission_crf)
        if args.route_trace:
            environment["LLAMA_MOE_CACHE_TRACE"] = str((ROOT / f"{args.output}.routes").resolve())
        if args.skip_gpu_misses:
            environment["LLAMA_MOE_CACHE_SKIP_GPU_MISSES"] = "1"
        if args.compact_cpu_ids:
            environment["LLAMA_MOE_CACHE_COMPACT_CPU_IDS"] = "1"
        if args.pin_decode:
            environment["LLAMA_MOE_CACHE_PINNED_DECODE"] = "1"
        if args.register_host:
            environment["GGML_CUDA_REGISTER_HOST"] = "1"
        if args.overlap_shared:
            environment["LLAMA_MOE_CACHE_OVERLAP_SHARED"] = "1"
        if args.prefetch_expert_rows is not None:
            environment["GGML_CPU_EXPERT_PREFETCH_ROWS"] = str(args.prefetch_expert_rows)
        if args.fuse_cpu_experts:
            environment["GGML_CPU_FUSE_SINGLE_TOKEN_EXPERTS"] = "1"
        if args.expert_threads is not None:
            environment["GGML_CPU_SINGLE_TOKEN_EXPERT_THREADS"] = str(args.expert_threads)
        if args.q5_pair:
            environment["GGML_CPU_Q5_K_PAIR"] = "1"
        if args.prefetch_expert_locality is not None:
            environment["GGML_CPU_EXPERT_PREFETCH_LOCALITY"] = str(args.prefetch_expert_locality)
        if args.prefetch_expert_stride is not None:
            environment["GGML_CPU_EXPERT_PREFETCH_STRIDE"] = str(args.prefetch_expert_stride)
        if args.stage_expert_output:
            environment["GGML_SCHED_STAGE_EXPERT_OUTPUT"] = "1"
        if args.ordered_cache_copy:
            environment["GGML_SCHED_ORDERED_CACHE_COPY"] = "1"
        if args.private_expert_q8:
            environment["GGML_CPU_EXPERT_PRIVATE_Q8_MAX_K"] = str(args.private_expert_q8)
        if args.early_moe_cpu:
            environment["GGML_SCHED_EARLY_MOE_CPU"] = {"all": "1", "uploads": "2", "no-uploads": "3"}[args.early_moe_cpu]
        if args.cpu_ranges:
            hook = str(ROOT.parent / "tools/cpu-ranges.so")
            environment["LD_PRELOAD"] = " ".join(p for p in (environment.get("LD_PRELOAD"), hook) if p)
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
        done = threading.Event()
        watcher = threading.Thread(target=bench.watch_production, args=(proc, done), daemon=True)
        watcher.start()
        try:
            bench.wait_ready(proc, port)
            libraries = bench.verify_libraries(proc, binary)
            bench.request(port, "completion", {
                "prompt": "Count to eight using short words.", "n_predict": 16, "temperature": 0,
                "cache_prompt": False, "ignore_eos": True,
            })
            data = trace_request(port, args.case, args.n_predict)
            record = {
                "case": args.case, "timings": data, "command": command, "libraries": libraries,
                "q8_rows": args.q8_rows, "admission_crf": args.admission_crf,
                "skip_gpu_misses": args.skip_gpu_misses,
                "compact_cpu_ids": args.compact_cpu_ids,
                "pin_decode": args.pin_decode,
                "register_host": args.register_host,
                "overlap_shared": args.overlap_shared,
                "prefetch_expert_rows": args.prefetch_expert_rows,
                "fuse_cpu_experts": args.fuse_cpu_experts,
                "expert_threads": args.expert_threads,
                "q5_pair": args.q5_pair,
                "prefetch_expert_locality": args.prefetch_expert_locality,
                "prefetch_expert_stride": args.prefetch_expert_stride,
                "stage_expert_output": args.stage_expert_output,
                "ordered_cache_copy": args.ordered_cache_copy,
                "private_expert_q8": args.private_expert_q8,
                "early_moe_cpu": args.early_moe_cpu,
            }
            (ROOT / f"{args.output}.json").write_text(json.dumps(record, indent=2) + "\n")
            print(json.dumps(data), flush=True)
        finally:
            done.set()
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("output")
    parser.add_argument("--case", required=True)
    parser.add_argument("--n-predict", type=int, default=192)
    parser.add_argument("--q8-rows", type=int, choices=(0, 4, 8))
    parser.add_argument("--admission-crf", type=float)
    parser.add_argument("--route-trace", action="store_true")
    parser.add_argument("--skip-gpu-misses", action="store_true")
    parser.add_argument("--compact-cpu-ids", action="store_true")
    parser.add_argument("--pin-decode", action="store_true")
    parser.add_argument("--register-host", action="store_true")
    parser.add_argument("--overlap-shared", action="store_true")
    parser.add_argument("--prefetch-expert-rows", type=int)
    parser.add_argument("--fuse-cpu-experts", action="store_true")
    parser.add_argument("--expert-threads", type=int)
    parser.add_argument("--q5-pair", action="store_true")
    parser.add_argument("--prefetch-expert-locality", type=int, choices=(1, 2, 3))
    parser.add_argument("--prefetch-expert-stride", type=int, choices=(64, 128))
    parser.add_argument("--stage-expert-output", action="store_true")
    parser.add_argument("--ordered-cache-copy", action="store_true")
    parser.add_argument("--private-expert-q8", type=int, choices=(512, 2048))
    parser.add_argument("--early-moe-cpu", nargs="?", const="all", choices=("all", "uploads", "no-uploads"))
    parser.add_argument("--cpu-ranges", action="store_true")
    run(parser.parse_args())

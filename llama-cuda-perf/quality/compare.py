#!/usr/bin/env python3
"""Compare the initial backup and the CUDA experiment on held-fixed prompts."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event, Thread
import time

from cases import CASES, SAMPLED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'results'))
import benchmark as bench

def variant_config(variant):
    environment = bench.clean_environment()
    if variant == 'backup':
        binary = HERE / 'backup/bin/llama-server'
        remove = {'--moe-cache-mib': 1, '--moe-cache-cpu-share': 1, '--backend-sampling': 0}
        common = iter(bench.BASE)
        flags = []
        for arg in common:
            if arg in remove:
                for _ in range(remove[arg]):
                    next(common)
            else:
                flags.append(arg)
        flags[flags.index('--parallel') + 1] = '4'
        flags.extend(bench.NGRAM)
        environment['LD_LIBRARY_PATH'] = str(HERE / 'backup/lib')
    else:
        binary = ROOT / ('candidate-cpu' if variant == 'cuda' else 'baseline') / 'bin/llama-server'
        flags = [*bench.BASE, '--spec-type', 'none']
        if variant == 'cuda':
            environment['GGML_CUDA_TU116_Q8_ROWS'] = '8'
            environment['LLAMA_MOE_CACHE_SKIP_GPU_MISSES'] = '1'
    return binary, flags, environment


def measure(port, case, temperature, reasoning_budget):
    name, category, prompt, reference, budget = case
    budget = max(budget, reasoning_budget + 640)
    seed = 17 if temperature else 42
    payload = {
        'model': bench.ALIAS,
        'messages': [{'role': 'user', 'content': prompt}],
        'temperature': temperature, 'seed': seed, 'top_k': 20, 'top_p': 0.95,
        'max_tokens': budget, 'cache_prompt': False,
    }
    start = time.monotonic()
    result = bench.request(port, 'v1/chat/completions', payload)
    choice = result['choices'][0]
    message = choice['message']
    content = message.get('content') or ''
    reasoning = message.get('reasoning_content') or ''
    if '<think>' in content and '</think>' in content and not reasoning:
        thought, content = content.split('</think>', 1)
        reasoning = thought.split('<think>', 1)[1].strip()
    return {
        'case': name, 'category': category, 'temperature': temperature, 'seed': seed,
        'budget': budget, 'reasoning_budget': reasoning_budget,
        'finish': choice['finish_reason'], 'content': content.strip(),
        'reasoning_content': reasoning, 'usage': result.get('usage'),
        'timings': result.get('timings'), 'elapsed_seconds': time.monotonic() - start,
    }


def run(args):
    smi = shutil.which('nvidia-smi')
    if smi is None or bench.gpu_memory(smi) >= 300 or not bench.production_is_idle():
        raise RuntimeError('The production model and GPU must be idle before the quality tests')
    choices = []
    for case in CASES:
        if args.cases and case[0] not in args.cases:
            continue
        if not args.sampled_only:
            choices.append((case, 0.0))
        if case[0] in SAMPLED and not args.greedy_only:
            choices.append((case, 0.7))
    if not choices:
        raise RuntimeError('No matching cases')
    output_path = HERE / args.output
    if output_path.exists():
        done_cases = {
            (row['case'], row['temperature']) for line in output_path.read_text().splitlines()
            if (row := json.loads(line))['variant'] == args.variant
        }
        choices = [(case, temp) for case, temp in choices if (case[0], temp) not in done_cases]
    if not choices:
        return
    binary, flags, environment = variant_config(args.variant)
    port = bench.port_number()
    command = [str(binary), *flags, '--port', str(port), '--reasoning-budget', str(args.reasoning_budget)]
    done = Event()
    with (HERE / f'{output_path.stem}-{args.variant}.server.log').open('a') as log, output_path.open('a') as output:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
        Thread(target=bench.watch_production, args=(proc, done), daemon=True).start()
        try:
            bench.wait_ready(proc, port)
            libraries = bench.verify_libraries(proc, binary)
            print(f'{args.variant} ready with {len(choices)} requests and {bench.gpu_memory(smi)} MiB', flush=True)
            for case, temp in choices:
                result = measure(port, case, temp, args.reasoning_budget)
                result.update(variant=args.variant, command=command, libraries=libraries)
                print(json.dumps(result, ensure_ascii=False), file=output, flush=True)
                use = result['usage'] or {}
                print(f"{args.variant} {case[0]} temp={temp:g} {result['finish']} "
                      f"{use.get('prompt_tokens', '?')}+{use.get('completion_tokens', '?')} tokens "
                      f"{result['elapsed_seconds']:.1f}s", flush=True)
        finally:
            done.set()
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=('backup', 'cuda', 'stock'))
    parser.add_argument('--cases', nargs='+')
    parser.add_argument('--reasoning-budget', type=int, default=384)
    parser.add_argument('--output', default='responses.jsonl')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--greedy-only', action='store_true')
    group.add_argument('--sampled-only', action='store_true')
    run(parser.parse_args())

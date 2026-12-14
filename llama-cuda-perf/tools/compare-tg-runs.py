#!/usr/bin/env python3
"""Summarize paired A/B measurements while validating the benchmark scope."""
import argparse
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
CASES = {'copy': 440, 'original': 69, 'sampling': 69, 'long16384': 16384}


def server_flags(row):
    command = row['command'][1:]
    i = command.index('--port')
    return tuple(command[:i] + command[i+2:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', default='tg-verify-')
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    records = [json.loads(line) for line in (ROOT/'results/benchmarks.jsonl').read_text().splitlines()]
    selected = [r for r in records if r['label'].startswith(args.prefix)]
    assert len({server_flags(r) for r in selected}) == 1, 'server arguments differ'
    assert all(r['timings']['predicted_n'] == 192 and r['timings']['prompt_n'] == CASES[r['case']] for r in selected)
    assert all(not any('/opt/llama/lib/' in t or '/opt/MATLAB/' in t for t in r['libraries']) for r in selected)
    for case, size in CASES.items():
        rows = {r['label'].removeprefix(args.prefix): r for r in selected if r['case'] == case}
        labels = sorted({k.rsplit('-',1)[0] for k in rows})
        pairs = [(rows[k+'-A'],rows[k+'-B']) for k in labels if k+'-A' in rows and k+'-B' in rows]
        expected = 1 if case == 'long16384' else 3
        if not args.allow_partial:
            assert len(pairs) == expected, f'{case}: expected {expected} pairs, got {len(pairs)}'
        if not pairs:
            continue
        same = sum(a['output_sha256'] == b['output_sha256'] for a,b in pairs)
        print(f'{case} ({size} prompt tokens), {len(pairs)} pairs, {same} identical output hashes')
        for metric in ['prompt_per_second','predicted_per_second']:
            a, b = [median(p[col]['timings'][metric] for p in pairs) for col in (0,1)]
            gains = [y['timings'][metric]/x['timings'][metric]-1 for x,y in pairs]
            pairwise = ' '.join(f'{gain:+.1%}' for gain in gains)
            print(f'  {metric}: {a:.2f} -> {b:.2f} ({b/a-1:+.2%}), paired {pairwise}')


if __name__ == '__main__':
    main()

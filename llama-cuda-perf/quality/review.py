#!/usr/bin/env python3
"""Display anonymized response pairs against the prewritten references."""
import argparse
import hashlib
import json
from pathlib import Path

from cases import CASES

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'matched-responses.jsonl'


def pair_order(case, temperature):
    key = f'{case}:{temperature:g}:quality-20261211'.encode()
    reverse = hashlib.sha256(key).digest()[0] % 2
    return ['cuda', 'backup'] if reverse else ['backup', 'cuda']


def pairs(path=RESULTS):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    table = {(row['case'], row['temperature'], row['variant']): row for row in rows}
    for name, category, _, reference, _ in CASES:
        for temp in (0.0, 0.7):
            order = pair_order(name, temp)
            if all((name, temp, variant) in table for variant in order):
                yield name, category, temp, reference, [table[name, temp, variant] for variant in order]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--category', nargs='+')
    parser.add_argument('--cases', nargs='+')
    parser.add_argument('--temps', nargs='+', type=float)
    parser.add_argument('--responses', type=Path, default=RESULTS)
    args = parser.parse_args()
    for name, category, temp, reference, rows in pairs(args.responses):
        if args.category and category not in args.category or args.cases and name not in args.cases or args.temps and temp not in args.temps:
            continue
        print(f'\n{name} [{category}, {temp:g}] Expected: {reference}')
        for label, row in zip('AB', rows):
            used = row['usage']['completion_tokens']
            print(f"{label} ({row['finish']}, {used} tokens)\n{row['content'] or '[no final answer]'}")


if __name__ == '__main__':
    main()

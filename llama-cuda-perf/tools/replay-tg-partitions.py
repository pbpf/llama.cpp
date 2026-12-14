#!/usr/bin/env python3
"""Compare group allocations within the existing MoE cache memory budget."""
import importlib.util
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('moe_cache_tune', ROOT / 'source/scripts/moe-cache-tune.py')
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)


def main(paths):
    traces = [sim.read_trace(path) for path in paths]
    first = traces[0]
    n_slots_of = sim.n_slots_of
    n_zero = min(first[1], 64)
    stock = [n_slots_of(g, 896, n_zero, first[1]) for g in first[2]]
    def alloc(g, slots):
        return sum(sim.pad(nb2*(slots+n_zero+1), g.alignment) for nb2 in g.nb2)
    budget = sum(alloc(g,n) for g,n in zip(first[2],stock))
    libraries = []
    for ig, n_stock in enumerate(stock):
        candidates = sorted(set([n_stock] + list(range(max(first[1], n_stock-112), n_stock+121, 8))))
        results = []
        for n in candidates:
            costs = []
            sim.n_slots_of = lambda *args: n
            for nl,nu,groups,records in traces:
                group = groups[ig]
                layers = set(group.layers)
                distilled = nl,nu,[group],[r for r in records if r[0] in layers]
                skip = max(0, sim.trace_tokens(distilled)-191)
                up,cpu = sim.replay(distilled,896,0.9,skip)
                costs.append(1000*(up/9.86 + cpu/23.5))
            results.append((n,alloc(first[2][ig],n),costs))
        libraries.append(results)
    reference = [sum(next(c for n,b,c in lib if n==ns)[i] for lib,ns in zip(libraries,stock)) for i in range(len(paths))]
    out = []
    for allocation in product(*libraries):
        bytes_used = sum(p[1] for p in allocation)
        if bytes_used > budget:
            continue
        rel = [sum(p[2][i] for p in allocation)/ref-1 for i,ref in enumerate(reference)]
        out.append((sum(rel)/len(rel), max(rel), [p[0] for p in allocation], rel, bytes_used))
    print(f'Default slots {stock}; GPU expert storage {budget/2**20:.1f} MiB; transfer cost baselines {reference}')
    for avg,worst,slots,rel,bytes_used in sorted(out)[:10]:
        print(f'{slots} {bytes_used/2**20:.2f} MiB mean {avg:+.2%}, max {worst:+.2%}: ' + ' '.join(f'{d:+.2%}' for d in rel))


if __name__ == '__main__':
    main(sys.argv[1:])

#!/usr/bin/env python3
"""Replay eviction policies on captured routes at the fixed cache budget and CPU share."""
from collections import defaultdict, deque
import heapq
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def load_simulator():
    spec = importlib.util.spec_from_file_location('moe_cache_tune', ROOT / 'source/scripts/moe-cache-tune.py')
    sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim)
    return sim


sim = load_simulator()
STOCK = sim.ClassLRU
BUDGET = 896
SHARE = 0.9


def eviction_class(half_life, score_kind):
    class Cache(STOCK):
        CRF_HALF_LIFE = half_life

        def victim(self, il):
            victim, best = -1, float('-inf')
            for cls in range(self.N_CLASS):
                slot = self.head[cls]
                while slot >= 0 and self.is_selected(il, self.key_of[slot]):
                    slot = self.next[slot]
                if slot < 0:
                    continue
                key = self.key_of[slot]
                if key < 0:
                    return slot
                layer = key // self.n_expert
                age = self.clock[layer] - self.last_use[key]
                score = (-self.decayed_crf(layer, key) if score_kind == 'crf' else age*2**(-cls*score_kind))
                if score > best:
                    victim, best = slot, score
            if victim < 0:
                raise RuntimeError('no cache victim')
            return victim

    return Cache


def oracle(trace, warm_tokens):
    """Offline diagnostic bound using future positions to decide admission and eviction."""
    _, n_used, groups, records = trace
    total_bytes = miss_bytes = 0
    first = min(il for il, _, _ in records)
    positions = defaultdict(deque)
    for pos, (il, _, ids) in enumerate(records):
        for e in set(ids):
            positions[il, e].append(pos)
    group_of = {il: g for g in groups for il in g.layers}
    capacities = {g: sim.n_slots_of(g, BUDGET, min(n_used, 64), n_used) for g in groups}
    resident = {g: {} for g in groups}
    heaps = {g: [] for g in groups}
    steps = 0
    for pos, (il, n_sel, ids) in enumerate(records):
        if il == first:
            steps += len(ids)//n_sel
        group = group_of[il]
        slots = resident[group]
        heap = heaps[group]
        for e in set(ids):
            key = (il, e)
            positions[key].popleft()
            next_pos = positions[key][0] if positions[key] else len(records)
            hit = key in slots
            if steps > warm_tokens:
                total_bytes += group.expert_bytes
                miss_bytes += (not hit)*group.expert_bytes
            if not capacities[group]:
                continue
            if not hit and len(slots) >= capacities[group]:
                while heap and slots.get(heap[0][1]) != -heap[0][0]:
                    heapq.heappop(heap)
                farthest, victim = heap[0]
                if next_pos >= -farthest:
                    continue
                heapq.heappop(heap)
                del slots[victim]
            slots[key] = next_pos
            heapq.heappush(heap, (-next_pos, key))
    return 1 - miss_bytes/total_bytes, miss_bytes/2**30/max(1, steps - warm_tokens)


def main(paths):
    traces = [sim.read_trace(path) for path in paths]
    warm = [max(0, sim.trace_tokens(trace) - 191) for trace in traces]
    for path, trace, skip in zip(paths, traces, warm):
        slots = [sim.n_slots_of(g, BUDGET, min(trace[1], 64), trace[1]) for g in trace[2]]
        hit, misses = oracle(trace, skip)
        print(f'{Path(path).stem}: {sim.trace_tokens(trace)} traced tokens, warmup {skip}, slots {slots}; '
              f'oracle weighted hits {hit:.1%}, misses {misses:.4f} GiB/token', flush=True)

    trials = [('stock', STOCK)]
    for half in (8, 16, 32, 64, 128, 256):
        for rank in (0.5, 1.0, 1.5, 'crf'):
            if half == 128 and rank == 1.0:
                continue
            trials.append((f'half={half},rank={rank}', eviction_class(half, rank)))
    scores = []
    reference = None
    for label, policy in trials:
        sim.ClassLRU = policy
        flows = [sim.replay(trace, BUDGET, SHARE, skip) for trace, skip in zip(traces, warm)]
        # Exclude other graph work. Rank by the approximate cost of host reads and PCIe uploads.
        costs = [1000*(cpu/23.5 + uploaded/9.86) for uploaded, cpu in flows]
        if reference is None:
            reference = costs
        rel = [c/r - 1 for c, r in zip(costs, reference)]
        scores.append((sum(rel)/len(rel), label, rel, flows))
    stock = next(x for x in scores if x[1] == 'stock')
    print('Baseline (H2D GiB/token, CPU GiB/token):', stock[3])
    for mean, name, rel, flows in sorted(scores):
        print(f'{name:23} mean {mean:+.1%} | {' '.join(f"{x:+.1%}" for x in rel)} | '
              + ' '.join(f'{up:.4f}/{cpu:.4f}' for up, cpu in flows))


if __name__ == '__main__':
    main(sys.argv[1:])

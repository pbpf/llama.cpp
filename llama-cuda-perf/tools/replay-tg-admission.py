#!/usr/bin/env python3
"""Replay temporary GPU fills without changing the expert cache size or CPU miss share."""

import argparse
from pathlib import Path
from statistics import mean

from importlib.util import module_from_spec, spec_from_file_location


ROOT = Path(__file__).resolve().parents[1]
SPEC = spec_from_file_location("moe_cache_tune", ROOT / "source/scripts/moe-cache-tune.py")
sim = module_from_spec(SPEC)
SPEC.loader.exec_module(sim)
StockCache = sim.ClassLRU


def cache_with_admission(half_life, admission_ratio):
    class AdmissionCache(StockCache):
        CRF_HALF_LIFE = half_life
        temporary_fills = 0

        def plan(self, layer, ids, n_used, zero_slots, count_cpu_misses):
            if len(ids) != n_used or zero_slots < n_used:
                return super().plan(layer, ids, n_used, zero_slots, count_cpu_misses)

            self.seen_gen += 1
            slots = self.slot_map[layer]
            misses = []
            for expert in dict.fromkeys(ids):
                self.seen[expert] = self.seen_gen
                key = layer*self.n_expert + expert
                self.use(layer, key)
                if slots[expert] < self.n_slots:
                    self.move(slots[expert], self.class_of(key))
                else:
                    misses.append(expert)

            cpu_count = min(count_cpu_misses(len(misses)), len(misses))
            if cpu_count:
                misses.sort(key=lambda expert: (self.crf[layer*self.n_expert + expert], expert))
                for slot, expert in enumerate(misses[:cpu_count]):
                    slots[expert] = self.n_slots + slot
                del misses[:cpu_count]

            for expert in sorted(misses):
                slot = self.victim(layer)
                incumbent = self.key_of[slot]
                key = layer*self.n_expert + expert
                if incumbent >= 0:
                    old_layer, old_expert = divmod(incumbent, self.n_expert)
                    # A rejected fill still runs on the GPU using a temporary slot.
                    if self.crf[key] < admission_ratio*self.decayed_crf(old_layer, incumbent):
                        type(self).temporary_fills += 1
                        continue
                    self.slot_map[old_layer][old_expert] = self.n_slots
                else:
                    self.n_filled += 1
                self.key_of[slot] = key
                slots[expert] = slot
                self.move(slot, self.class_of(key))
            self.clock[layer] += 1
            return len(misses), cpu_count

    return AdmissionCache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    traces = [sim.read_trace(path) for path in args.traces]
    warmup = [max(0, sim.trace_tokens(trace) - 191) for trace in traces]

    def replay(cache):
        sim.ClassLRU = cache
        result = []
        for trace, skip in zip(traces, warmup):
            cache.temporary_fills = 0
            h2d, cpu = sim.replay(trace, 896, 0.9, skip)
            result.append((h2d, cpu, cache.temporary_fills))
        return result

    baseline = replay(StockCache)
    assert replay(cache_with_admission(128, 0.0)) == baseline
    print("Cases:", ", ".join(path.stem for path in args.traces))
    print("Stock H2D/CPU GiB per token:", [(round(up, 5), round(cpu, 5)) for up, cpu, _ in baseline])

    measurements = []
    for half_life in (32, 64, 128, 256):
        for ratio in (0.75, 1.0, 1.25, 1.5):
            flows = replay(cache_with_admission(half_life, ratio))
            cost = [up/9.86 + cpu/23.53 for up, cpu, _ in flows]
            reference = [up/9.86 + cpu/23.53 for up, cpu, _ in baseline]
            changes = [new/old - 1 for new, old in zip(cost, reference)]
            measurements.append((mean(changes), half_life, ratio, changes, flows))
    for average, half_life, ratio, changes, flows in sorted(measurements):
        per_case = " ".join(f"{change:+.1%}" for change in changes)
        temporary = " ".join(str(count) for _, _, count in flows)
        print(f"Half-life {half_life:3}; admission {ratio:.2f}; estimated traffic time {average:+.1%} "
              f"({per_case}); temporary GPU fills {temporary}")


if __name__ == "__main__":
    main()

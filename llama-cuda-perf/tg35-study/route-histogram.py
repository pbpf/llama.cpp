from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

lab = Path(__file__).resolve().parents[1]
spec = spec_from_file_location("moe_tune", lab / "source/scripts/moe-cache-tune.py")
sim = module_from_spec(spec)
spec.loader.exec_module(sim)
reference = sim.ClassLRU

for name in ("tg-route-copy", "tg-route-original", "tg-route-sampling", "tg35-k-scales-long"):
    trace = sim.read_trace(lab / f"results/{name}.routes")
    _, _, _, rows = trace
    omit = sim.trace_tokens(trace) - 191
    first = min(row[0] for row in rows)
    hist = Counter()
    phase = {"tokens": 0}

    class Counts(reference):
        def plan(self, layer, ids, n_used, n_zero, n_cpu):
            if layer == first:
                phase["tokens"] += len(ids)//n_used
            up, cpu = super().plan(layer, ids, n_used, n_zero, n_cpu)
            if phase["tokens"] > omit:
                hist[cpu, up] += 1
            return up, cpu

    sim.ClassLRU = Counts
    sim.replay(trace, 896, 0.9, omit)
    cpu = Counter()
    for (experts, _), count in hist.items():
        cpu[experts] += count
    print(f"{name}: {sum(hist.values())} decode layers, CPU experts histogram {dict(sorted(cpu.items()))}")
    print("  No CPU and no upload:", hist[0,0], "CPU with no upload:", sum(count for (c,u),count in hist.items() if c and not u))

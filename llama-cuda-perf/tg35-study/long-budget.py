"""Summarize observed intervals and replay the recorded single-token expert routes."""
from collections import defaultdict
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sqlite3

lab = Path(__file__).resolve().parents[1]
results = lab / "results"
name = "tg35-k-scales-long"
with sqlite3.connect(f"file:{results / (name + '.sqlite')}?mode=ro", uri=True) as db:
    lo, hi = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='TG long16384'").fetchone()
    spans = defaultdict(list)
    for start, end, label in db.execute("""
            SELECT start,end,'GPU kernels' FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start>=? AND end<=?
            UNION ALL SELECT start,end,'GPU copies' FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>=? AND end<=?
            UNION ALL SELECT start,end,'CPU MoE' FROM NVTX_EVENTS WHERE start>=? AND end<=? AND text='CPU MoE graph'
            """, (lo,hi,lo,hi,lo,hi)):
        spans[label].append((start,end))
    blocks = db.execute("""
        SELECT gridX, blockY, COUNT(*), SUM(k.end-k.start)
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
        WHERE k.start>=? AND k.end<=? AND s.value LIKE '%mul_mat_vec_q8_0_warp_rows%'
        GROUP BY 1,2 ORDER BY 4 DESC
        """, (lo,hi)).fetchall()
    transfers = db.execute("""
        SELECT SUM(bytes), SUM(end-start), COUNT(*)
        FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE start>=? AND end<=? AND copyKind=1 AND srcKind=0 AND bytes>=262144
        """, (lo,hi)).fetchone()

def duration(intervals):
    covered = 0
    right = 0
    for start, end in sorted(intervals):
        if end > right:
            covered += end - max(right, start)
            right = end
    return covered

gpu = spans['GPU kernels'] + spans['GPU copies']
cpu = spans['CPU MoE']
fg = duration(gpu)
fc = duration(cpu)
union = duration(gpu+cpu)
print(f"Instrumented TG {(hi-lo)/1e6:.2f} ms. GPU active {fg/1e6:.2f} ms. CPU MoE {fc/1e6:.2f} ms.")
print(f"Overlap {(fg+fc-union)/1e6:.2f} ms. Outside both {(hi-lo-union)/1e6:.2f} ms.")
print("Turing Q8_0 grid X, block Y, launches and total ms:")
for grid, cta, calls, ns in blocks:
    print(f" {grid:6} {cta:3} {calls:7} {ns/1e6:8.2f}")
bw, ns, count = transfers
print(f"Pageable H2D >=256 KiB: {count} copies, {bw/1e9:.3f} GB, {ns/1e6:.1f} ms accumulated, {bw/ns:.2f} GB/s.")
spec = spec_from_file_location("replay", lab / "tools/replay-tg-cache.py")
replay = module_from_spec(spec)
spec.loader.exec_module(replay)
sim = replay.sim
for case in ("tg-route-copy", "tg-route-original", "tg-route-sampling", name):
    trace = sim.read_trace(results/(case+".routes"))
    skip = sim.trace_tokens(trace)-191
    uploaded, experts = sim.replay(trace, 896, 0.9, skip)
    hits, misses = replay.oracle(trace, skip)
    # The earlier large prefill ubatches are absent from the cache-hook trace.
    # These are estimates based on the recorded lookups.
    print(f"{case}: {skip} recorded warm-up tokens; replay H2D {uploaded:.4f} GiB/tok, CPU {experts:.4f} GiB/tok; "
          f"offline future-aware ceiling {hits:.1%} hits and {misses:.4f} GiB/tok missed")

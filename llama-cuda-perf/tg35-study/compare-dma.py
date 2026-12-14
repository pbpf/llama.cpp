"""Separate weight DMA and CPU expert work in the two long-prompt traces."""
from pathlib import Path
import sqlite3

results = Path(__file__).resolve().parents[1] / "results"
names = ("tg35-k-scales-long", "tg35-dma-long-profile")

def covered(spans):
    total = right = 0
    for start, end in sorted(spans):
        if end > right:
            total += end - max(start, right)
            right = end
    return total

def ms(ns):
    return ns / 1e6

for name in names:
    with sqlite3.connect(f"file:{results / (name + '.sqlite')}?mode=ro", uri=True) as db:
        window = db.execute("SELECT start, end FROM NVTX_EVENTS WHERE text='TG long16384'").fetchone()
        lo, hi = window
        cpu = db.execute("""SELECT start, end FROM NVTX_EVENTS
                         WHERE text='CPU MoE graph' AND start>=? AND end<=?""", window).fetchall()
        kernels = db.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start>=? AND end<=?",window).fetchall()
        copies = db.execute("SELECT start, end, bytes, copyKind, srcKind FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>=? AND end<=?",
                           window).fetchall()
        register = db.execute("""SELECT COUNT(*), SUM(r.end-r.start)
                              FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
                              WHERE s.value LIKE 'cudaHostRegister%'""").fetchone()
        sync = db.execute("""SELECT COUNT(*), SUM(r.end-r.start)
                           FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
                           WHERE r.start>=? AND r.end<=? AND s.value LIKE 'cudaStreamSynchronize%'""", window).fetchone()
    gpu = kernels + [entry[:2] for entry in copies]
    gpu_ns = covered(gpu)
    cpu_ns = covered(cpu)
    print(name)
    print(f" TG {ms(hi-lo):7.1f} ms, GPU {ms(gpu_ns):7.1f} ms, CPU MoE {ms(cpu_ns):7.1f} ms")
    print(f" CPU/GPU overlap {ms(cpu_ns+gpu_ns-covered(cpu+gpu)):7.1f} ms")
    print(f" cudaHostRegister throughout run: {register[0]} calls, {ms(register[1] or 0):.1f} ms")
    print(f" cudaStreamSynchronize in TG: {sync[0]} calls, {ms(sync[1] or 0):.1f} ms")
    for label, src in (("pageable",0),("pinned",1)):
        h2d = [(a,b,n) for a,b,n,d,s in copies if d==1 and n>=262144 and s==src]
        if h2d:
            elapsed = sum(b-a for a,b,_ in h2d)
            size = sum(n for _,_,n in h2d)
            overlap = covered(cpu) + covered([(a,b) for a,b,_ in h2d]) - covered(cpu + [(a,b) for a,b,_ in h2d])
            print(f" {label} H2D >=256 KiB: {size/1e9:.3f} GB in {ms(elapsed):.1f} ms accumulated, "
                  f"{size/elapsed:.2f} GB/s; {ms(overlap):.1f} ms overlap with CPU MoE")

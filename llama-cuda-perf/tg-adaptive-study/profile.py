import sqlite3,statistics as st
from collections import defaultdict
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
lab=Path(__file__).resolve().parents[1]
spec=spec_from_file_location('sim',lab/'source/scripts/moe-cache-tune.py')
sim=module_from_spec(spec)
spec.loader.exec_module(sim)
trace=sim.read_trace(lab/'results/tg35-k-scales-long.routes')
rows=[]
class Stats(sim.ClassLRU):
    def plan(self,il,ids,n_used,n_zero,n_cpu):
        u,c=super().plan(il,ids,n_used,n_zero,n_cpu)
        rows.append((il,c,u))
        return u,c
sim.ClassLRU=Stats
sim.replay(trace,896,0.9,30)
rows=rows[-7640:]
db=sqlite3.connect(f'file:{lab}/results/tg35-dma-long-profile.sqlite?mode=ro',uri=True)
window=db.execute("select start,end from NVTX_EVENTS where text='TG long16384'").fetchone()
def times(n,k):
    return [a for a, in db.execute("select end from CUPTI_ACTIVITY_KIND_MEMCPY where start>=? and end<=? and bytes=? and copyKind=? order by start",(*window,n,k))]
begin=times(32,2)
end=times(65536,1)
dt=defaultdict(list)
dur=defaultdict(list)
copies=[a for a, in db.execute("select start from CUPTI_ACTIVITY_KIND_MEMCPY where start>=? and end<=? and bytes>=262144 and copyKind=1 order by start",window)]
cpu=[(b-a)/1000 for a,b in db.execute("select start,end from NVTX_EVENTS where text='CPU MoE graph' and start>=? and end<=? order by start",window)]
assert len(begin)==len(end)==len(cpu)==len(rows)
from bisect import bisect
err=0
for (i,c,u),lo,hi,t in zip(rows,begin,end,cpu):
    err+=int(bisect(copies,hi)-bisect(copies,lo)!=3*u)
    dt[c+u,u].append((hi-lo)/1000)
    dur[c+u,u].append(t)
print('upload disagreements',err)
for key in sorted(dt):
    print(*key,len(dt[key]),round(st.median(dt[key]),2),round(st.median(dur[key]),2))

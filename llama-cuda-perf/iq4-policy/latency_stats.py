import sys,statistics as st
from pathlib import Path
from collections import defaultdict
for n in sys.argv[1:]:
    data=[[int(v) for v in z.split('route-latency ')[-1].split()] for z in Path(n+'.server.log').read_text().splitlines() if 'route-latency ' in z]
    assert len(data)==31595
    for tag,rows in [('all',data),('16k',data[-7639:])]:
        g=defaultdict(list)
        for i,t,h,c,u,time in rows:
            if t!=1 or i==39 or u>1:continue
            assert h+c+u==8
            g[(c+u,u)].append(time)
        print(n,tag,'miss, no upload (n, median_us, capped_mean_us), 1 upload (...)')
        for m in range(9):
            def view(up):
                w=g[(m,up)]
                return [len(w),round(st.median(w)),round(st.mean(min(x,1500) for x in w))] if w else []
            print(m,view(0),view(1))

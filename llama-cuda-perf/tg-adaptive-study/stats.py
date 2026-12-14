import struct, sys, json, statistics as st
from collections import defaultdict
from pathlib import Path
from traces import load
cases=['copy','original','sampling','long16384']
def read(name):
    rows=list(struct.iter_unpack('<7q',Path(name+'.bin').read_bytes()))
    result=defaultdict(list)
    step=0
    for r,after in zip(rows,rows[1:]+[rows[-1]]):
        tm,i,n,h,c,u,b=r
        if n!=1:
            step=0
            continue
        if i==0: step+=1
        if step==1 and i==0: key=len(result)
        if step and 0<=i<40:
            result[key].append((i,h,c,u,b,after[0]-tm))
    return list(result.values())[1:]
def base_tokens(prefix):
    data=Path(prefix+'.tokens').read_bytes()
    return list(struct.unpack(f'<{len(data)//4}i',data))
def report(name,verbose=False):
    r=read(name)
    assert len(r) in (3,4) and all(len(x)==7640 for x in r),[len(x) for x in r]
    stats=[json.loads(l) for l in Path('benchmarks.jsonl').open() if json.loads(l)['label']==name]
    toks=base_tokens(name)
    orig=base_tokens('record-A')
    assert len(toks)==len(r)*192+16
    for j,case in enumerate(r):
        assert all(h+c+u==8 and u*(1835008 if i<8 else 1900544 if i<32 else 2301952)==b for i,h,c,u,b,d in case)
        n=191
        hit=sum(e[1] for e in case)/n/3.2
        dma=sum(e[4] for e in case)/n/1e6
        cpu=sum(c*(1835008 if i<8 else 1900544 if i<32 else 2301952) for i,h,c,u,b,d in case)/n/1e6
        t=stats[j]['timings']
        start=16+j*192
        diff=sum(toks[q]!=orig[q] for q in range(start,start+192))
        times=[sum(x[5] for x in case[o:o+40])/1000 for o in range(0,7600,40)]
        print('%-14s %-9s %5.2f %5.2f %5.2f %6.1f %5.1f %3d %5.2f'%(name,cases[j],t['predicted_per_second'],1000/st.median(times),hit,cpu,dma,diff,max(times)))
    if verbose:
        costs=defaultdict(list)
        for case in r:
            for i,h,c,u,b,dt in case:
                if i==39: continue
                costs[i,c+u,u].append(dt)
        for m in range(1,9):
            w=[]
            for i in range(39):
                a,b=costs[i,m,0],costs[i,m,1]
                if min(len(a),len(b))>=4:
                    w.append(st.median(b)-st.median(a))
            if w: print('misses',m,'upload impact (us)',round(st.median(w),1),'layers',len(w))
if __name__=='__main__':
    print('label          case       TG   median hits% cpuMB  dmaMB diff max_ms')
    for label in sys.argv[1:]:
        report(label,True)

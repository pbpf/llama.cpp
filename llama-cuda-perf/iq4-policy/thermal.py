import statistics as st
from analyze import *
def take(n,t0,t1):
    p=Path(n+'.cpu-proc')
    if not p.exists():return [-1]*3
    times=[list(map(float,x.split())) for x in p.read_text().splitlines()[1:]]
    x=[r for r in times if t0<r[0]<t1]
    if len(x)<2:return [-1]*3
    return [100*(x[-1][1]-x[0][1])/(x[-1][0]-x[0][0]),st.mean(r[4]for r in x),st.mean(r[3]for r in x)]
def rows():
    for r in readfile('benchmarks.jsonl'):
        n=r['label']
        if r['case']!='long16384' or not Path(n+'.cpu-proc').exists():continue
        a,b=r['case_start'],r['case_end']
        t=b-r['timings']['predicted_ms']/1000
        pp=take(n,a+2,t-1)
        tg=take(n,t+.15,b-.15)
        yield dict(name=n,pp_cpu_pct=pp[0],pp_cpu_C=pp[1],pp_MHz=pp[2],tg_cpu_pct=tg[0],tg_cpu_C=tg[1],tg_MHz=tg[2])
if __name__=='__main__':
    table('heat.tsv',list(rows()))

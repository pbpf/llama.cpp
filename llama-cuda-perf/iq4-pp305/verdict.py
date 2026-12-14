from statistics import mean
from analyze import data
from report import summarize

def aggregate(rows):
    return (len(rows),
            16384000*len(rows)/sum(r['pp_ms'] for r in rows),
            191000*len(rows)/sum(r['tg_ms'] for r in rows),
            mean(r['server_s'] for r in rows),
            sum(r['pp']>305 and r['tg']>35 for r in rows))
r=list(data())
for name in ['guard','qsa4fused','qsa2fused']:
    sample=[v for v in r if v['variant']==name and
        (v['phase']=='finalsix' or (name=='qsa2fused' and v['phase']=='six'))]
    if sample:
        n,pp,tg,sec,ok=aggregate(sample)
        print(f'{name}\t{n} rounds\tPP {pp:.3f}\tTG {tg:.3f}\t{sec:.3f} seconds\t{ok}/{n} both')

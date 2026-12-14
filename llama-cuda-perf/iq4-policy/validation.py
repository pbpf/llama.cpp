import analyze as a
from pathlib import Path
import csv,statistics as st,json,os
def summary(rows):
    n=len(rows)
    if n==0:return {}
    return dict(n=n,both=sum(r['pp']>285 and r['tg']>35 for r in rows),
        pp=16384000*n/sum(r['pp_ms'] for r in rows),
        tg=191000*n/sum(r['tg_ms'] for r in rows),
        pp_min=min(r['pp'] for r in rows),pp_max=max(r['pp'] for r in rows),
        tg_min=min(r['tg'] for r in rows),tg_max=max(r['tg'] for r in rows),
        server_s=st.mean((r['pp_ms']+r['tg_ms'])/1000 for r in rows),
        peak=max(r['MiB'] for r in rows),
        cpu=max(r['cpu_C'] for r in rows),
        hit=st.mean(r['hit'] for r in rows))
def allgroups():
    rows=list(a.data())
    groups={}
    def add(name,q):
        if q:groups[name]=q
    refs=list(csv.DictReader(open('../iq4-xs-cache/trials.tsv'),delimiter='\t'))
    for v in refs:
        for k in ['pp','tg','pp_ms','tg_ms','MiB','hit','cpu_C']:v[k]=float(v[k])
    for m in [896,1280]:
        add(f'previous_{m}',[r for r in refs if r['label'].startswith(f'confirm-{m}-32-')])
        add(f'local_{m}',[r for r in rows if r['phase']=='final' and r['cache']==m and r['variant']=='base'])
    for worker in range(6,13):
        add(f'guard_{worker}',[r for r in rows if r['phase'].startswith('final') and r['threads']==worker and r['variant']=='guard'])
    add('event_6',[r for r in rows if r['phase']=='finalsix' and r['variant']=='event'])
    for v in ['base','guard','event']:
        add(f'fixed_{v}',[r for r in rows if r['phase'].startswith('fixed') and r['variant']==v])
    return groups
if __name__=='__main__':
    groups=allgroups()
    z=[dict(name=name,**summary(q)) for name,q in groups.items()]
    a.table('comparison.tsv',z)
    for d in z:print('{name} {both}/{n} PP {pp:.2f} ({pp_min:.2f}~{pp_max:.2f}) TG {tg:.2f} ({tg_min:.2f}~{tg_max:.2f})'.format(**d))

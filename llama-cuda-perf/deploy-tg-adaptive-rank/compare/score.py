from pathlib import Path
from statistics import mean
import csv, json
here=Path(__file__).resolve().parent
base=here.parent
lab=base.parent
def db(p):
    return [json.loads(t) for t in p.read_text().splitlines()]
data=db(lab/'tg-rank-new/benchmarks.jsonl')+db(base/'retry/benchmarks.jsonl')
production=json.loads((base/'verify-production.json').read_text())['tests']
rows=[]
def stats(name,s):
    assert len(s) and len(s)%4==0
    assert all(r['timings']['predicted_n']==192 and r['timings']['cache_n']==0 for r in s)
    def totals(s):
        t=[r['timings'] for r in s]
        return sum(a['prompt_n'] for a in t)*1e3/sum(a['prompt_ms'] for a in t),sum(a['predicted_n']-1 for a in t)*1e3/sum(a['predicted_ms'] for a in t)
    a,b=totals(s)
    c,d=totals([r for r in s if r['case']=='long16384'])
    print(name, *(f'{v:.2f}' for v in [a,b,c,d]))
    rows.append([name,a,b,c,d])
def get(*names):
    return [r for r in data if r['label'] in names]
stats('896 B3+B4',get('core-B3','core-B4'))
stats('896 B3',get('core-B3'))
stats('896 B4',get('core-B4'))
stats('832 port 8081',production)
for n in ['c832','repeat832','trace-B832']:
    s=get(n)
    if len(s)==4:
        assert all(r['output_sha256']==p['output_sha256'] for r,p in zip(s,production))
        stats('832 '+n,s)
s=get('c832','repeat832','trace-B832')
if len(s)==12:stats('832 private combined',s)
with (here/'rates.tsv').open('w') as f:
    w=csv.writer(f,delimiter='\t')
    w.writerow(['run','PP_all','TG_all','PP_16k','TG_16k'])
    w.writerows(rows)
for n in ['repeat832','trace-B832']:
    x=list(csv.DictReader(open(base/'retry'/f'{n}.monitor'),delimiter=' '))
    print(n,'peak C',max(float(r['temp']) for r in x),'pkg_throttle',int(x[-1]['pkg_throttle'])-int(x[0]['pkg_throttle']),'io_psi_10s_max',max(float(r['io_psi']) for r in x),'rx MB',round((int(x[-1]['rx'])-int(x[0]['rx']))/1e6))

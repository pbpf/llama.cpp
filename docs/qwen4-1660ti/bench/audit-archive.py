"""Verify the published evidence without launching any inference processes."""
import csv, json, hashlib, math, subprocess
from pathlib import Path
from summarize import summary, agg

D=Path(__file__).resolve().parent.parent
L=D/'logs'
def get(p):return json.loads(p.read_text())
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
def close(a,b):return math.isclose(float(a),float(b),abs_tol=1e-7)
def git(*args):return subprocess.check_output(['git','-C',str(D),'rev-parse',*args],text=True).strip()

for c in get(D/'commits.json'):
    assert git(c['commit']+'^{tree}')==c['tree']
    assert git(c['commit']+'^')==c['parent']
for name,count in [('trials',42),('comparison',15),('vision-comparison',6)]:
    rows=read(D/(name+'.tsv'))
    assert len(rows)==count
    assert len(set(r['input'] for r in rows))==1
    for r in rows:
        item=summary(L/(r['label']+'.json'))
        for k,v in item.items():
            assert str(v)==r[k],(name,r['label'],k,v,r[k])
    print(name,'reconstructed',len(rows))
for mode,r in get(D/'results.json').items():
    rows=[summary(L/f'r{i}{mode}.json') for i in range(1,6)]
    assert agg(rows)==[r[k]for k in ('n','PP','TG','min_pp','max_pp','min_tg','max_tg','peak_mib','both')]
    print(mode,r['PP'],r['TG'])
ref=get(L/'fixedA.json')['results']
for r in read(D/'fixed.tsv'):
    label=r['label']
    f=get(L/(label+'.json'))
    assert f['peak']==int(r['peak'])
    assert close(r['pp'],16384000/f['results'][-1]['timings']['prompt_ms'])
    assert close(r['tg'],191000/f['results'][-1]['timings']['predicted_ms'])
    assert [x['input_sha256']for x in f['results']]==[x['input_sha256']for x in ref]
    assert sum(a['output_sha256']==b['output_sha256']for a,b in zip(f['results'],ref))==int(r['matched_outputs'])
    trace=read(L/(label+'.steps.tsv'))
    assert [int(x['step']) for x in trace]==list(range(784))
    for field,n in [('match16k',192),('match768',768)]:
        assert sum(int(x['reference_match']) for x in trace[-n:])==int(r[field])
    ms=sorted(int(x['interval_ns'])*1e-6 for x in trace[-191:])
    for field,i in [('p50',95),('p95',181)]:assert close(r[field],round(ms[i],4))
    print(label,'matched',r['match16k'],'of 192')
for name in ('vision','installed','preset-check','preset-default'):
    data=get(D/(name+'.json'))
    assert data['modalities']['vision'] and len(data['checks'])>=3 and all(x['pass'] for x in data['checks'])
for name in ('production-speed','production-fresh'):
    data=get(D/(name+'.json'))
    t=data['results'][-1]['timings']
    assert t['prompt_n']==16384 and t['predicted_n']==192 and t['cache_n']==0
    assert close(data['results'][-1]['pp'],16384000/t['prompt_ms'])
    assert close(data['results'][-1]['tg'],191000/t['predicted_ms'])
assert all(r['match'] for r in get(D/'production-fresh.json')['results'])
print('Fixed continuation, image input and production checks verified')

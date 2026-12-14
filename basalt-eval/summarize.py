import json,statistics as st,csv,sys
from pathlib import Path
path=Path(sys.argv[1] if len(sys.argv)>1 else 'replay.tsv')
r=list(csv.DictReader(path.open(),delimiter='\t'))
assert len(r)==32 and all(int(x['steps'])==191 for x in r)
speed=json.loads(Path('../llama-cuda-perf/deploy-tg-direct-dma/verify-production.json').read_text())
cases=['copy','original','sampling','long']
def report(tag,vals,ms):
    a,b=([w for e,w in vals if e==kind] for kind in ['llama','basalt'])
    assert len(a)==len(b)==4
    t,u=st.median(a),st.median(b)
    print(f'{tag:10} {t:8.4f} {u:8.4f} {(t/u-1)*100:+6.2f}% {t-u:+8.4f} {ms:8.4f} {(ms/(ms-t+u)-1)*100:+6.2f}% [{min(a):6.3f},{max(a):6.3f}] [{min(b):6.3f},{max(b):6.3f}]')
    pair=[]
    for j in range(0,8,2):
        q=dict(vals[j:j+2])
        pair.append((q['llama']/q['basalt']-1)*100)
    print('  paired CPU change (%)',' '.join(f'{j:+.2f}' for j in pair))
print('Case        llama   basalt    speed  saved_ms prior_ms TG_model    A_range(ms)   B_range(ms)')
prior=[]
for i,case in enumerate(cases):
    ms=speed['checks'][i]['timings']['predicted_per_token_ms']
    prior.append(ms)
    report(case,[(x['engine'],float(x['ms_per_step']))for x in r if x['case']==case],ms)
runs=[]
for n in range(1,9):
    group=[x for x in r if int(x['run'])==n]
    assert len(group)==4
    runs.append((group[0]['engine'],st.mean(float(x['ms_per_step'])for x in group)))
report('equal_mix',runs,st.mean(prior))
print('Each pass mean (ms per decode step, CPU expert subgraph alone)',[round(t,4) for e,t in runs])
print('Faults during measurement (major, minor)',*[sum(int(x[k]) for x in r) for k in ['major_faults','minor_faults']])
print('TG_model is only the arithmetic effect of replacing this slice in isolation, if its entire measured time difference carries over to production. GPU overlap and contention may change that difference.')

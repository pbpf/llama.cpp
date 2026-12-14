import json
import statistics
import struct
from pathlib import Path
from analyze import readfile, table

def integers(p,fmt):
    return [v for v, in struct.iter_unpack(fmt,p.read_bytes())]
reference=integers(Path('guard-reference.tokens'),'<i')
assert len(reference)==784
by_run={}
ref={}
for row in readfile('../iq4-policy/benchmarks.jsonl'):
    if row['label']=='probe-1280-32-guard':
        ref[row['case']]=row['output_sha256']
for row in readfile('benchmarks.jsonl'):
    if row['label'].startswith('fixed'):
        assert row['output_sha256']==ref[row['case']],row['label']
        by_run.setdefault(row['label'],[]).append(row['case'])
data=[]
for name,cases in by_run.items():
    if len(cases)!=4:
        continue
    q=integers(Path(name+'.tokens'),'<i')
    assert len(q)==len(reference)
    t=integers(Path(name+'.tokens.times'),'<q')[-192:]
    diffs=sorted((b-a)/1e6 for a,b in zip(t,t[1:]))
    assert diffs[0]>0
    data.append(dict(label=name,forced_hashes=4,
        sampler_agreement_16k=sum(a==b for a,b in zip(q[-192:],reference[-192:])),
        sampler_agreement_total=sum(a==b for a,b in zip(q[16:],reference[16:])),
        p50_ms=statistics.median(diffs),p95_ms=diffs[181],max_ms=diffs[-1]))
table('fixed-sequence.tsv',data)
for row in data:print(row)

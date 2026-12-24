"""Analyze separate teacher-forced runs relative to the current installed sampler."""
from pathlib import Path
import struct,json,csv,statistics
from summarize import summary
D=Path(__file__).resolve().parent.parent
L=D/'logs'
def tape(stem,suffix='tokens',fmt='<i'):
 vals=[x[0]for x in struct.iter_unpack(fmt,(L/(stem+'.'+suffix)).read_bytes())]
 assert len(vals)==784,(stem,len(vals))
 return vals
ref=tape('fixedA')
rref=json.loads((L/'fixedA.json').read_text())['results']
rows=[]
for p in sorted(L.glob('fixed*.json')):
 if not summary(p):continue
 d=json.loads(p.read_text())
 assert [r['input_sha256']for r in d['results']]==[r['input_sha256']for r in rref]
 agree=sum(a['output_sha256']==b['output_sha256']for a,b in zip(d['results'],rref))
 tok=tape(p.stem)
 t=tape(p.stem,'tokens.times','<q')[-192:]
 ms=sorted((b-a)*1e-6 for a,b in zip(t,t[1:]))
 row=dict(label=p.stem,pp=d['pp'],tg=d['tg'],matched_outputs=agree,match16k=sum(a==b for a,b in zip(tok[-192:],ref[-192:])),match768=sum(a==b for a,b in zip(tok[16:],ref[16:])),p50=round(ms[95],4),p95=round(ms[181],4),peak=d['peak'])
 print(row)
 rows.append(row)
with (D/'fixed.tsv').open('w')as f:
 writer=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t');writer.writeheader();writer.writerows(rows)

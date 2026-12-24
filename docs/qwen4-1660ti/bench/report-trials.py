from pathlib import Path
import csv,json,re,hashlib,math
from summarize import summary,agg,D,L
from confirm import specs
def results():
 groups={x:[] for x in 'ABF'}
 details=[]
 spec=specs()
 for i in range(1,6):
  for x in 'ABF':
   label=f'r{i}{x}'
   f=L/(label+'.json')
   if not f.exists():continue
   j=json.loads(f.read_text())
   s=summary(f)
   if not s:continue
   t=j['results'][-1]['timings']
   assert j['spec']==label+':'+spec[x] and len(j['results'])==4
   c=j['cmd'];env=j['env']
   assert all(c[c.index(k)+1]==v for k,v in {'--ctx-size':'131072','--batch-size':'2048','--ubatch-size':'512','--parallel':'1','--moe-cache-mib':'1280','--moe-cache-cpu-share':'0.9','--cache-type-k':'q8_0','--cache-type-v':'q8_0','--spec-type':'none','--threads':'6','--threads-batch':'8','--reasoning':'on'}.items())
   assert env['LLAMA_MOE_PREFETCH_MIB']=='32'
   assert all(int(r['timings']['cache_n'])==0 and r['timings']['predicted_n']==192 for r in j['results'])
   assert [r['timings']['prompt_n'] for r in j['results']]==[440,69,69,16384]
   assert all('/opt/MATLAB' not in lib and (x=='A' or '/opt/llama/' not in lib) for lib in j['libs'])
   assert len(j['weights'])==2
   details.append(s)
   groups[x].append(s)
 assert len({s['input']for s in details})==1
 with (D/'comparison.tsv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=details[0].keys(),delimiter='\t')
  writer.writeheader();writer.writerows(details)
 for name,rows in groups.items():
  if rows:
   print(name,agg(rows),'unique natural long responses',len(set(x['out']for x in rows)))
 print('all validated',len(details))
if __name__=='__main__':results()

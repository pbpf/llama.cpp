import hashlib,sys,json,re,statistics,csv
from pathlib import Path
D=Path(__file__).resolve().parent.parent
L=D/'logs'
def summary(entry):
 data=json.loads(entry.read_text())
 if 'pp' not in data:return None
 log=(L/(data['label']+'.server.log')).read_text(errors='ignore')
 def last(pattern,blank=''):
  vals=re.findall(pattern,log)
  return vals[-1] if vals else blank
 rows=data['results']
 t=rows[-1]['timings']
 assert t['predicted_n']==192 and t['prompt_n']==16384
 assert t['cache_n']==0 and t.get('draft_n',0)==0
 return dict(label=data['label'],mode=data['mode'],ctx=data['cmd'][data['cmd'].index('--ctx-size')+1],cache=data['cmd'][data['cmd'].index('--moe-cache-mib')+1],pp=round(16384000/t['prompt_ms'],3),tg=round(191000/t['predicted_ms'],3),peak=data['peak'],hit=last(r'ubatch\s*<=\s*8:.*?hit rate = ([0-9.]+)%'),sent=last(r'ubatch\s*<=\s*8:.*?uploaded = ([0-9.]+) MiB'),borrow=last(r'moved \d+ layers [^\n]*?, (\d+) slots',0),prefetch=last(r'prefetched ([0-9.]+) MiB'),compute=last(r'CUDA0 compute buffer (?:size )?=\s+([0-9.]+) MiB'),throttle_ms=data['throttle_ms'],pp_ms=t['prompt_ms'],tg_ms=t['predicted_ms'],load=round(data['load_time'],2),input=hashlib.sha256(''.join(x['input_sha256'] for x in rows).encode()).hexdigest(),out=rows[-1]['output_sha256'],short=','.join(x['output_sha256'][:10] for x in rows[:-1]),settings=data['spec'])
def agg(rows):
 pp=16384000*len(rows)/sum(x['pp_ms']for x in rows)
 tg=191000*len(rows)/sum(x['tg_ms']for x in rows)
 return [len(rows),round(pp,2),round(tg,2),min(x['pp']for x in rows),max(x['pp']for x in rows),min(x['tg']for x in rows),max(x['tg']for x in rows),max(x['peak']for x in rows),sum(x['pp']>330 and x['tg']>39 for x in rows)]
if __name__=='__main__':
 rows=[r for r in (summary(f) for f in sorted(L.glob('*.json'),key=lambda x:x.stat().st_mtime)) if r and not r['label'].startswith('fixed')]
 if not rows:exit()
 with (D/'trials.tsv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t');writer.writeheader();writer.writerows(rows)
 print('label PP TG peak hit sent borrow prefetch compute throttle_ms input output')
 for x in rows:
  print(' '.join(str(x[k]) for k in 'label pp tg peak hit sent borrow prefetch compute throttle_ms'.split()),x['input'][:8],x['out'][:8])
 for name in sorted(set(x['settings'].partition(':')[2] for x in rows)):
  group=[x for x in rows if x['settings'].partition(':')[2]==name]
  print('total',name,*agg(group))

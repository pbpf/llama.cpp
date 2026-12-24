"""Balanced fresh-process comparisons of the selected profiles. Run separately from the tuning screen."""
from pathlib import Path
import sys,subprocess,json
from summarize import summary,agg
D=Path(__file__).resolve().parent.parent
L=D/'logs'
def specs():
 picked=(D/'candidate.txt').read_text().strip()
 assert picked.startswith('F:')
 return dict(A='A',B='B',F=picked)
def report():
 groups={x:[] for x in 'ABF'}
 for f in sorted(L.glob('r[1-5][ABF].json')):
  row=summary(f)
  if row:
   assert row['settings']==row['label']+':'+specs()[row['mode']]
   groups[row['mode']].append(row)
 records=[v for rows in groups.values() for v in rows]
 if not records:return
 assert len(set(r['input']for r in records))==1
 for x,rows in groups.items():
  if rows:print(x,agg(rows),flush=True)
 if all(len(rows)==5 for rows in groups.values()):
  stats={x:dict(zip(['n','PP','TG','min_pp','max_pp','min_tg','max_tg','peak_mib','both'],agg(rows)))for x,rows in groups.items()}
  (D/'results.json').write_text(json.dumps(stats,indent=2))
def run():
 import os
 opts=specs();sp=[]
 for i,order in enumerate(('ABF','FBA','BFA','AFB','FAB'),1):
  for arm in order:
   label='r'+str(i)+arm
   dest=L/(label+'.json')
   if dest.exists() and summary(dest):
    continue
   sp.append(label+':'+opts[arm])
 if sp:
  subprocess.run([sys.executable,'-Bu','bench/ab.py',*sp],cwd=D,check=True)
 report()
 assert (D/'results.json').exists()
if __name__=='__main__':
 if '--run' in sys.argv:run()
 else:report()

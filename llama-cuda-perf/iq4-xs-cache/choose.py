"""Select a candidate based on screening only and keep confirmation samples separate."""
import analyze
from pathlib import Path
import json,sys
rows=[r for r in analyze.data() if r['label'].startswith('screen-')]
def select(rows):
    screened=[r for r in rows if r['both'] and r['cache']>896]
    valid=[r for r in screened if r['prefetch']==32 or any(m['cache']==r['cache'] and m['prefetch']==32 and m['pp']<r['pp'] for m in rows)]
    best=max(r['worst_pct'] for r in valid)
    near=[r for r in valid if best-r['worst_pct']<0.35]
    return min(near,key=lambda v:(v['MiB'],-v['worst_pct']))
if __name__=='__main__':
    labels=[*Path('screen.txt').read_text().splitlines(),*Path('supplemental.txt').read_text().splitlines()]
    if len(rows)<len(labels) and '--estimate' not in sys.argv:raise ValueError('not complete')
    win=select(rows)
    print('Selected',win['label'],'worst margin',win['worst_pct'])
    if '--estimate' in sys.argv:sys.exit(0)
    assert [r['label'] for r in rows]==labels
    Path('winner.json').write_text(json.dumps(win,indent=2))
    w='confirm-%d-%d-'%(win['cache'],win['prefetch'])
    b='confirm-896-32-'
    todo=[w+'a',b+'a',b+'b',w+'b',w+'c',b+'c',b+'d',w+'d',w+'e',b+'e']
    with Path('confirm.txt').open('x') as f:f.write('\n'.join(todo)+'\n')

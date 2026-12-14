"""Compare both schedulers' layer actions on one set of routes."""
from collections import defaultdict, Counter
from pathlib import Path
import csv
def analyze(name):
    rows=[tuple(map(int,row.split())) for row in Path(name+'.audit').read_text().splitlines()]
    n=4*40*191
    assert len(rows)==2*n
    counts={}
    for version,part in zip('AB',(rows[:n],rows[n:])):
        for tag,il,h,c,u in part:
            assert h+c+u==8 and 0<=u<=1 and 0<=tag<4 and 0<=il<40
            counts.setdefault((version,c+u),Counter()).update(layers=1,cpu=c,hits=h,uploads=u)
    out=[]
    for version in 'AB':
        for m in range(9):
            c=counts[version,m]
            out.append(dict(arm=version,misses=m,**c,upload_percent=round(100*c['uploads']/c['layers'],3)))
    with open(name+'-decisions.tsv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]),delimiter='\t')
        w.writeheader()
        w.writerows(out)
    return {k:v for k,v in counts.items()}
if __name__=='__main__':
    for label in ('series','separate'):
        counts=analyze(label)
        print(label)
        for m in range(9):
            activity=[counts[arm,m] for arm in 'AB']
            print(m,*(round(100*c['uploads']/c['layers'],2) for c in activity))

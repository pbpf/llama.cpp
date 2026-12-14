from itertools import product
from pathlib import Path
from statistics import mean
import sys
if len(sys.argv)==1:
    print(0,0,1,128,0,0,0)
    for th,fl,p,h,r,lo in product((3,4,5,6),(2,3),[1,2],[16,32,64,128],[0,0.35,0.6,0.9],[0.75,1.1,1000]):
        if fl>=th and lo!=1000 or lo<r: continue
        print(th,fl,p,h,r,lo,0)
    sys.exit()
for path in sys.argv[1:]:
    data=[list(map(float,row.split())) for row in Path(path).read_text().splitlines()]
    print(path)
    def report(r):
        print(' '.join('%g'%n for n in r[:7]),'|',' '.join('%.2f'%n for n in r[-5:]),'|',' '.join('%+.2f'%(r[j]-data[0][j]) for j in range(7,27,5)))
    report(data[0])
    for metric in [lambda r:r[-2],lambda r:-r[-5]]:
        for r in sorted(data,key=metric)[:4]:report(r)

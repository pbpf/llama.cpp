from pathlib import Path
import statistics as st
from stats import read
import sys
for name in sys.argv[1:]:
    layers=[r for case in read(name) for r in case]
    bins=[[] for _ in range(9)]
    warm=[]
    for i,h,c,u,b,d in layers:
        if i!=39:
            bins[c+u].append((d,u))
    print(name, 'miss-count median us',' '.join('%d'%st.median([e[0] for e in x]) if x else '-' for x in bins))
    print('n-uploads',' '.join(f'{100*sum(e[1] for e in x)/len(x):.1f}' if x else '-' for x in bins))

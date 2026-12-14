from pathlib import Path
from traces import load
from stats import read,base_tokens
import sys
ref=load('record-A.routes')
for arg in sys.argv[1:]:
    rows=load(arg+'.routes')
    total=mismatch=intersection=0
    for (i,n,ids),(j,m,js) in zip(ref,rows):
        assert i==j and n==m and len(ids)==len(js)
        for k in range(0,len(ids),8):
            a,b=ids[k:k+8],js[k:k+8]
            total+=1
            mismatch+=int(a!=b)
            intersection+=len(set(a)&set(b))
    tokens=base_tokens(arg)
    tape=base_tokens('record-A')
    print(arg,'total',total,'exact order',round(100*(1-mismatch/total),3),'set common %',round(100*intersection/total/8,3),'samples',len(tokens),'changed',sum(a!=b for a,b in zip(tokens,tape)))

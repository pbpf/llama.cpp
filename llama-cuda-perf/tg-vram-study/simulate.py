from pathlib import Path
from collections import defaultdict
import sys
def read(data):
    blocks=defaultdict(list)
    for line in open(data):
        if not line.startswith("EV "): continue
        _,key,op,addr,size,*args=line.split()
        if op=='R':
            if blocks[key]:yield blocks[key]
            blocks[key]=[]
        else:blocks[key].append([op,int(addr),int(size),args[0] if args else '',args[-6] if len(args)>=6 else ''])
    yield from blocks.values()
def make(events):
    pairs={}
    alloc={}
    for i,(op,addr,size,name,typ) in enumerate(events):
        if op=='A':
            assert addr not in alloc
            alloc[addr]=i
            pairs[i]=[size,name,typ,len(events)]
        else:
            if addr not in alloc:
                a=next(p for p in alloc if p<addr and addr+size==p+pairs[alloc[p]][0])
                pairs[alloc[a]][0]-=size
            else:
                n=alloc.pop(addr)
                assert size==pairs[n][0],(events[i],events[n])
                pairs[n][3]=i
    return pairs
def sim(ev,mode,order,diag=False):
    events=make(ev)
    todo=[(order(i,s,n,t,e),i,s,n,t,e) for i,(s,n,t,e) in events.items()]
    ops=[(a,1,i,s,n,t) for a,i,s,n,t,e in todo]+[(e,0,i,s,n,t) for a,i,s,n,t,e in todo]
    end=live=peak=0
    alloc={}
    name=''
    for ts,op,i,s,n,t in sorted(ops):
        if op:
            prev=0;gaps=[]
            for a,b,_,_ in sorted(alloc.values()):
                if a-prev>=s:gaps.append((a-prev,prev))
                prev=b
            a=prev if not gaps else (gaps[0] if mode=='first' else min(gaps,key=lambda u:(u[0],-u[1])))[1]
            if a+s>end:
                end=a+s;name=n
                if diag and end>=350*2**20:
                    print(n,' '.join(f'{z}:{x/2**20:.1f}-{y/2**20:.1f}' for x,y,z,_ in sorted(alloc.values()) if y-x>=1024*1024 or x>=75*1024*1024))
            alloc[i]=(a,a+s,n,ts)
            live+=s;peak=max(peak,live)
        else:
            del alloc[i];live-=s
    return round(end/2**20,2),round(peak/2**20,2),name
if __name__=='__main__':
 data=next(g for g in read('events.server.log') if any(e[2]>260*2**20 for e in g))
 for mode in ('best','first'):
    for x in (0,100,300,1000,3000):
        print(mode,x,sim(data,mode,lambda i,s,n,t,e: -1 if x and e-i>=x and t=='NONE' else i,x==1000 and mode=='best'))
    for z in [16,32,48,64,80,96,128,256]:
        print(mode,'lookahead',z,sim(data,mode,lambda i,s,n,t,e: -1 if e-i>=1000 and t=='NONE' else i-z if t=='CUSTOM' or 'sel_rows' in n else i))

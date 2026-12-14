"""Run only on human-reviewed code. Use python3 -IBS random_checks.py 11 12 ..."""
from pathlib import Path
import json, random, signal, resource, sys, os, tempfile, copy
sys.path.insert(0,str(Path(__file__).resolve().parent))
import code_checks as cc
from blind import pairs

def ref_merge(intervals):
    # Build groups by pairwise positive intersection, not by the generated merge algorithm.
    groups=[]
    for lo,hi in intervals:
        overlaps=[g for g in groups if max(g[0],lo)<min(g[1],hi)]
        groups=[g for g in groups if g not in overlaps]
        groups.append((min([lo]+[x for x,y in overlaps]),max([hi]+[y for x,y in overlaps])))
    return sorted(groups)
def more_intervals(s):
    fn=cc.load_function(s,'merge_half_open')
    rng=random.Random(251214)
    for i in range(200):
        vals=[]
        for _ in range(rng.randrange(24)):
            a=rng.randint(-32,24); b=a+rng.randint(1,11)
            vals.append((a,b))
        if i%5==0 and vals:vals.append(vals[0])
        rng.shuffle(vals)
        expected=ref_merge(vals)
        arg=copy.deepcopy(vals)
        y=fn(arg)
        assert arg==vals and y==expected,(arg,vals,y,expected)
    return 200
def more_graphs(s):
    fn=cc.load_function(s,'min_hops')
    rng=random.Random(261214)
    for i in range(200):
        nodes=list(range(rng.randint(1,20)))
        graph={u:[v for v in nodes if rng.random()<0.22] for u in nodes if rng.random()<.88}
        src=rng.choice(nodes);dest=rng.choice(nodes)
        d={src:0}
        # Repeated edge relaxation gives shortest unweighted distances.
        for _ in range(len(nodes)-1):
            for u,edges in graph.items():
                if u in d:
                    for v in edges:d[v]=min(d.get(v,len(nodes)),d[u]+1)
        expected=d.get(dest,-1)
        ans=fn(copy.deepcopy(graph),src,dest)
        assert ans==expected,(graph,src,dest,ans,expected)
    return 200
methods={'interval-code':(cc.intervals,more_intervals),'bfs-code':(cc.bfs,more_graphs)}
if __name__=='__main__':
    items=[(i,t,a,b) for i,t,a,b in pairs() if t['case'] in methods and str(i) in sys.argv[1:]]
    assert len(items)==len(sys.argv)-1 and items
    resource.setrlimit(resource.RLIMIT_CPU,(4,5))
    resource.setrlimit(resource.RLIMIT_AS,(256*1024**2,)*2)
    resource.setrlimit(resource.RLIMIT_FSIZE,(0,0))
    with tempfile.TemporaryDirectory() as td:
        os.chdir(td)
        for i,t,a,b in items:
            for label,r in zip('AB',[a,b]):
                signal.alarm(2)
                try:
                    counts=[f(r['content']) for f in methods[t['case']]]
                    print(i,label,sum(counts),'passed')
                except Exception as e:
                    print(i,label,type(e).__name__,str(e)[:240])
                finally:signal.alarm(0)

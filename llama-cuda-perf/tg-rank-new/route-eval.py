"""Replay the actual CPU cache planner on every recorded route, not just on misses.
The server tallies include the warmup. The exported per-prompt counts do not.
"""
from pathlib import Path
from traces import sim
import sys,subprocess,struct,json,re,csv,collections
root=Path(__file__).resolve().parent
sizes=[1835008,1900544,2301952]
def replay(run,mode,validate):
    cases=[row for row in map(json.loads,Path('benchmarks.jsonl').read_text().splitlines()) if row['label']==run]
    assert len(cases) in (3,4)
    l,n,groups,records=sim.read_trace(run+'.routes')
    assert (l,n)==(41,8)
    mtp=bool(cases[0]['timings'].get('draft_n'))
    assert len(groups)==3+int(mtp)
    assert [g.expert_bytes for g in groups[:3]]==sizes
    assert [sim.n_slots_of(g,896,8,8) for g in groups]==([83,269,83,0] if mtp else [86,277,86])
    raw=bytearray()
    for il,n,ids in records:
        assert il<40 and n==8 and len(ids)<=256
        raw.extend(struct.pack('<'+'i'*(len(ids)+2),il,len(ids),*ids))
    cmd=['./replay-rank' if mode=='B' else './replay',str(int(mtp)),str(int(mode!='A'))]
    out=subprocess.run(cmd,input=raw,capture_output=True)
    assert out.returncode==0,(run,out.stderr[-360:])
    st=[tuple(map(int,row.split())) for row in out.stdout.splitlines()]
    assert len(st)==len(records)
    h,m,c,u=map(int,out.stderr.split())
    assert c+u==m
    log=Path(run+'.server.log').read_text()
    counts=re.findall(r'ubatch <= 8: hits = (\d+), misses = (\d+) \((\d+) on the CPU\)',log)
    if validate and mtp:assert len(counts)==1
    if counts and validate:assert (h,m,c)==tuple(map(int,counts[0])),(run,(h,m,c),counts)
    selected=[]
    # The server holds back a 4-token prefill tail per prompt. The last layer of this
    # tail has only 8 routes when non-speculative; verify all subsequent decode frames.
    starts=[i+40 for i,(il,n,*_) in enumerate(st) if il==0 and n==32]
    assert len(starts)==len(cases)+1,(run,starts)
    for i,case in enumerate(cases):
        start=starts[i+1]
        j=start
        while j<len(st) and st[j][1] in (8,16):
            j+=1
        t=case['timings']
        # A single extra frame sometimes precedes the next prompt. Only count
        # the frames required to generate this completion's 191 decode steps.
        end=start+40*(t['predicted_n']-1-t.get('draft_n_accepted',0))
        assert j-end in (0,40) and all(x[1]==8 for x in st[end:j]),(run,i,j,end)
        steps=st[start:end]
        assert len(steps)%40==0
        for k,(il,n,*_) in enumerate(steps):
            assert il==k%40 and n==steps[(k//40)*40][1]
        t=case['timings']
        two=sum(1 for il,n,*_ in steps if il==0 and n==16)
        one=len(steps)//40-two
        assert two==t.get('draft_n',0),(run,t,two)
        assert two+one+t.get('draft_n_accepted',0)==t['predicted_n']-1,(run,t,one,two)
        hits=cpu=upload=weighted=choices=bytes_cpu=bytes_pcie=0
        for il,n,hits0,c0,u0,wh in steps:
            b=sizes[(il>=8)+(il>=32)]
            hits+=hits0;cpu+=c0;upload+=u0;weighted+=wh;choices+=n
            bytes_cpu+=c0*b;bytes_pcie+=u0*b
        selected.append(dict(run=run,policy=mode,case=case['case'],steps=t['predicted_n']-1,single=one,pair=two,hits=hits,cpu=cpu,upload=upload,weighted_hits=weighted,choices=choices,cpu_bytes=bytes_cpu,pcie_bytes=bytes_pcie))
    if validate:
        print(run,len(st),'lookups',h,m,c,u,'small batch hits/misses/CPU/upload, verified' if counts else 'small batch hits/misses/CPU/upload, replay only')
    return selected
if __name__=='__main__':
    for run in sys.argv[1:]:
        mode=run.split('-')[1][0]
        actual=replay(run,mode,True)
        if mode=='A':
            actual+=replay(run,'C' if actual[0]['pair'] else 'B',False)
        with open(run+'.decisions.tsv','w') as f:
            w=csv.DictWriter(f,delimiter='\t',fieldnames=list(actual[0]))
            w.writeheader()
            w.writerows(actual)
        for s in actual:
            print(s['policy'],s['case'],s['pair'],s['single'],round(s['hits']*100/(s['hits']+s['cpu']+s['upload']),2),round(s['pcie_bytes']/1e6/s['steps'],2))

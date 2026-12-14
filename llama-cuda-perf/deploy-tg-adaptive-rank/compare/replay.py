from pathlib import Path
import csv,sys,json
base=Path('../../tg-rank-new').resolve()
sys.path.insert(0,str(base))
src=(base/'route-eval.py').read_text().split("if __name__")[0]
src=src.replace('def replay(run,mode,validate):','def replay(run,mode,validate,budget):')
src=src.replace('assert [sim.n_slots_of(g,896,8,8) for g in groups]==([83,269,83,0] if mtp else [86,277,86])','slots=[sim.n_slots_of(g,budget,8,8) for g in groups];assert slots[0]==slots[2] and not mtp')
a=src.index('    cmd=')
b=src.index('    out=subprocess',a)
src=src[:a]+'''    cmd=['./slots','0','1',str(slots[1]),str(slots[0])]
    '''+src[b:].lstrip()
src=src.replace('    selected=[]','''    if validate and run=="trace-B832":assert (h,m,c)==(107059,147827,130102)
    selected=[]''')
exec(src)
runs=sys.argv[1:]
with Path('benchmarks.jsonl').open('w') as f:
    for p in [base/'benchmarks.jsonl',Path('../retry/benchmarks.jsonl')]:
        for r in map(json.loads,p.read_text().splitlines()):
            if r['label'] in runs:f.write(json.dumps(r)+'\n')
allrows=[]
for run in runs:
    for size in (896,832):
        actual=(size==832)==(run=='trace-B832')
        rows=replay(run,'B',actual,size)
        assert len(rows)==4
        if actual and size==896:
            ref=list(csv.DictReader(open(run+'.decisions.tsv'),delimiter='\t'))
            for x,y in zip(rows,ref):
                assert all(str(x[k])==y[k] for k in y), (x,y)
        for row in rows:allrows.append(dict(mib=size,actual=actual,**row))
        print(run,size,[(row['case'],round(100*row['hits']/row['choices'],2),round(row['cpu_bytes']/row['steps']/1e6,2),round(row['pcie_bytes']/row['steps']/1e6,2)) for row in rows])
        print('all',round(100*sum(r['hits'] for r in rows)/sum(r['choices'] for r in rows),2),*[round(sum(r[k] for r in rows)/sum(r['steps'] for r in rows)/1e6,2) for k in ('cpu_bytes','pcie_bytes')])
with Path('replay.tsv').open('w') as f:
    w=csv.DictWriter(f,delimiter='\t',fieldnames=list(allrows[0]))
    w.writeheader()
    w.writerows(allrows)

from pathlib import Path
import sys,subprocess,re,struct,json
import build
import traces,policy
from guard import guarded
def setup(name):
    code=Path('search.cpp').read_text()
    s=policy.base if name=='base' else guarded()
    assert policy.extract(s)==policy.extract(Path('obj/'+('sham' if name=='base' else name)+'/llama-moe-cache.cpp').read_text())
    code=code.replace('#include "search.inc"',policy.extract(s)).replace('            if(r.tag<0)continue;', '''            fprintf(stderr,"%d %d %d %zu %zu %zu\\n",r.tag,r.i,r.n,hit,cpu.size(),fills.size());
            if(r.tag<0)continue;''')
    p=Path('obj')/('sim'+name)
    p.mkdir(exist_ok=True)
    (p/'replay.cpp').write_text(code)
    subprocess.run('g++ -O2 -std=c++17 replay.cpp -o replay'.split(),cwd=p,env=build.env,check=True)
def replay(label,mode):
    n=label.split('-')[1]
    trace=Path(label+'.bin')
    if not trace.exists():traces.make([Path(label+'.routes')],trace)
    exe=Path('obj')/('sim'+mode)/'replay'
    proc=subprocess.run([str(exe),str(trace),{'896':'542','1280':'778'}[n]],env=build.env,input='16 0 0 1 5 2.4 0.825\n',text=True,capture_output=True,check=True)
    rows=[list(map(int,line.split())) for line in proc.stderr.splitlines()]
    server=Path(label+'.server.log').read_text()
    check=''
    for typ in ['<=','>']:
        h,c,u=[sum(row[k] for row in rows if (row[2]<=64)==(typ=='<=')) for k in [3,4,5]]
        if mode==label.split('-')[-1]:
            a=re.search(r'ubatch +'+typ+r' 8: hits = (\d+), misses = (\d+) \((\d+) on the CPU\)',server)
            assert (h,c+u,c)==tuple(map(int,a.groups())),((h,c+u,c),a.groups())
            check='verified'
    values=list(map(float,proc.stdout.split()[22:27]))
    return label,mode,*values[:3],values[4],check
if __name__=='__main__':
    if 'build' in sys.argv:
        for mode in ['base','guard']:setup(mode)
    out=[]
    for label in ['trace-896-32-base','trace-1280-32-base','probe-1280-32-guard']:
        if not Path(label+'.routes').exists() or 'ubatch <=' not in Path(label+'.server.log').read_text():continue
        for name in ['base','guard']:
            z=replay(label,name)
            print(z);out.append(z)
    with open('routing.tsv','w') as f:
        print('label','policy','hit_pct','cpu_MB','host_upload_MB','uploads_per_token','runtime',sep='\t',file=f)
        for q in out:print(*q,sep='\t',file=f)

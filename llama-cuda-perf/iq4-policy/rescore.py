import sys,subprocess,statistics as st
from pathlib import Path
import build
def run(no,up,slots=778):
    s=Path('search.cpp').read_text()
    i=s.index('        static double cost0')
    j=s.index('        const int size[]',i)
    s=s[:i]+f'''        static double cost0[]={{{",".join(map(str,no))}}};
        static double cost1[]={{{",".join(map(str,up))}}};
'''+s[j:]
    Path('measured.cpp').write_text(s)
    subprocess.run('g++ -march=native -O3 -std=c++17 measured.cpp -o measured'.split(),env=build.env,check=True)
    rows=[]
    for n in [896,1280]:
        p=Path(f'scored-{n}')
        with p.open('w') as out:
            subprocess.run(['./measured',f'routing-{n}.bin',str(slots)],stdin=open('choices'),stdout=out,check=True)
        rows.append([list(map(float,l.split())) for l in p.read_text().splitlines()])
    q=[]
    for a,b,line in zip(*rows,Path('choices').read_text().splitlines()):
        assert a[:7]==b[:7]
        z=[st.mean(pair) for pair in zip(a,b)]
        q.append([line,*[round(z[k],3) for k in [22,23,24,25,27,28,29,30]]])
    print(q[0])
    for a in sorted(q,key=lambda r:r[4]+r[8])[:5]:print(a)
    for a in sorted(q,key=lambda r:r[4])[:4]:print(a)
if __name__=='__main__':run(*[list(map(int,z.split(','))) for z in sys.argv[1:]])

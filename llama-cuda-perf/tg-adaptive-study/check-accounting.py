from pathlib import Path
import struct,subprocess
from traces import load
from stats import read
for label in ('test-0_3','test-7_1','test-7_2'):
    trace=load(label+'.routes')
    tags={}
    for j,idx in enumerate([8463,16167,23871]):
        for k in range(idx-7640,idx):tags[k]=j
    assert len(trace)==23871
    file=Path(label+'.input')
    with file.open('wb') as f:
        for i,(il,n,ids) in enumerate(trace):
            f.write(struct.pack('<4i',int(i==0),tags.get(i,-1),il,len(ids)))
            f.write(struct.pack(f'<{len(ids)}i',*ids))
        # The four-case reporter expects one more group. Repeat the last measured group only after all checked rows.
        for il,n,ids in trace[-7640:]:
            f.write(struct.pack('<4i',0,3,il,len(ids)))
            f.write(struct.pack(f'<{len(ids)}i',*ids))
    mode=int(label.startswith('test-7'))
    out=subprocess.run(['./replay',file,'check'],input=str(mode)+' 0 0 0 0 0 0\n',capture_output=True,text=True)
    assert out.returncode==0,(out.returncode,out.stderr[-230:])
    actual=[(tag,i,h,c,u) for tag,case in enumerate(read(label)) for i,h,c,u,_,_ in case]
    replay=[tuple(map(int,r.split())) for r in out.stderr.splitlines() if not r.startswith("3 ")]
    print(label,len(actual),'layer decisions, mismatch',sum(a!=b for a,b in zip(actual,replay)))
    assert len(actual)==3*191*40 and replay==actual

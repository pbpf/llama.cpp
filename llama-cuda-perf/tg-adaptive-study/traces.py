from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
from collections import Counter
import sys,struct
lab=Path(__file__).resolve().parents[1]
spec=spec_from_file_location('sim',lab/'source/scripts/moe-cache-tune.py')
sim=module_from_spec(spec)
spec.loader.exec_module(sim)
def load(name):
    t=sim.read_trace(name)
    assert t[:2]==(41,8)
    assert [(sim.n_slots_of(g,896,8,8),g.expert_bytes) for g in t[2]]==[(86,1835008),(277,1900544),(86,2301952)]
    return t[3]
def make(paths,out):
    with open(out,'wb') as file:
        for key,path in enumerate(paths):
            rows=load(path)
            end=len(rows)
            tags=[-1]*len(rows)
            count=4 if len(paths)==1 else 1
            for j in reversed(range(count)):
                while rows[end-1][0]!=39 or len(rows[end-1][2])!=8:
                    end-=1
                for idx in range(end-7640,end):
                    i,n,ids=rows[idx]
                    assert i==(idx-end)%40 and n==len(ids)==8
                    tags[idx]=key+j
                end-=7640
                if j:
                    end-=1
                    while len(rows[end-1][2])!=8 or rows[end-1][0]!=39:
                        end-=1
            for k,(i,n,ids) in enumerate(rows):
                assert len(ids)%n==0 and n==8 and len(ids)<=256
                file.write(struct.pack('<4i',int(k==0),tags[k],i,len(ids)))
                file.write(struct.pack(f'<{len(ids)}i',*ids))
            print(path,len(rows),Counter(tags))
if __name__=='__main__':
    if len(sys.argv)>1:
        make([Path(sys.argv[1])],sys.argv[2])
    else:
        make([lab/f'results/{name}.routes' for name in ['tg-route-copy','tg-route-original','tg-route-sampling','tg35-k-scales-long']],'separate.bin')
        make([Path('diagnose-A.routes')],'series.bin')

"""Check the GGUF header and individual tensor payloads after a full binary prefix comparison."""
from pathlib import Path
import struct,json,hashlib,mmap,sys
a=next(Path('/home/benchmark/Download').glob('Qwen4-35B-A3B-UD-Q4_K_M-00001*.gguf'))
b=Path('/opt/llama/models')/a.name
def tensors(f):
    def unpack(fmt):
        return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))
    assert f.read(4)==b'GGUF'
    ver,nt,nmeta=unpack('IQQ')
    assert ver==3
    def string():return f.read(unpack('Q')[0]).decode()
    def skip(t,n=1):
        if t==8:
            for _ in range(n):
                l=unpack('Q')[0]; f.seek(l,1)
        elif t==9:
            for _ in range(n):skip(*unpack('IQ'))
        else:f.seek(n*[1,1,2,2,4,4,4,1,None,None,8,8,8][t],1)
    for i in range(nmeta):
        name=string();typ=unpack('I')[0]
        if name=='general.alignment':
            assert typ==4 and unpack('I')[0]==32
        else:skip(typ)
    rows=[]
    for i in range(nt):
        name=string()
        dims=unpack('Q'*unpack('I')[0])
        typ,offset=unpack('IQ')
        rows.append((offset,name,dims,typ))
    begin=(f.tell()+31)//32*32
    return begin,sorted(rows)
size=a.stat().st_size
assert b.stat().st_size==size
with a.open('rb') as new,b.open('rb') as old:
    start,ts=tensors(new)
    assert tensors(old)==(start,ts)
    with mmap.mmap(new.fileno(),0,access=mmap.ACCESS_READ) as m,mmap.mmap(old.fileno(),0,access=mmap.ACCESS_READ) as o:
        assert m[:start]==o[:start]
        print('header',start,'tensors',len(ts),'bytes',size,flush=True)
        changes=[]
        for i,(offset,name,dims,typ) in enumerate(ts):
            p=start+offset
            q=(start+ts[i+1][0]) if i+1<len(ts) else size
            # Use --known-prefix only when cmp already found the first differing byte.
            if '--known-prefix' in sys.argv and q<=22180463712:continue
            if any(m[j:min(j+1048576,q)]!=o[j:min(j+1048576,q)] for j in range(p,q,1048576)):
                changes.append(name)
                print(name,p,q,hashlib.sha256(memoryview(m)[p:q]).hexdigest(),hashlib.sha256(memoryview(o)[p:q]).hexdigest(),flush=True)
        print('changed count',len(changes),'outside MTP block', [x for x in changes if not x.startswith('blk.40.')])

"""Compare the actual GGUF tokenizer entries without loading the tensor data."""
import json,struct,hashlib
from pathlib import Path
sizes={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def chunks(data):
    offset=0
    def num(fmt):
        nonlocal offset
        v=struct.unpack_from('<'+fmt,data,offset)[0]
        offset+=struct.calcsize('<'+fmt)
        return v
    def string():
        nonlocal offset
        n=num('Q')
        assert offset+n<=len(data)
        s=data[offset:offset+n]
        offset+=n
        return s
    def skip(typ):
        nonlocal offset
        if typ in sizes:offset+=sizes[typ]
        elif typ==8:
            n=num('Q')
            offset+=n
        elif typ==9:
            elem=num('I')
            n=num('Q')
            if elem in sizes: offset+=sizes[elem]*n
            else:
                for _ in range(n):skip(elem)
        else: raise ValueError(typ)
        assert offset<=len(data)
    assert num('4s')==b'GGUF' and num('I')==3
    nten=num('Q'); nmeta=num('Q')
    fields={}
    for _ in range(nmeta):
        name=string().decode()
        i=offset
        skip(num('I'))
        fields[name]=hashlib.sha256(data[i:offset]).hexdigest()
    return fields
info=json.load(open('metadata.json'))
out={}
for kind in info:
    with open(info[kind]['shards'][0]['path'],'rb') as f: fields=chunks(f.read(16*1024*1024))
    out[kind]=fields
a,b=out.values()
tok=[x for x in a.keys()|b.keys() if x.startswith('tokenizer.')]
assert len(tok)>0 and all(a.get(x)==b.get(x) for x in tok)
print('All',len(tok),'tokenizer fields identical. Changed metadata keys:',sorted(x for x in a.keys()|b.keys() if a.get(x)!=b.get(x)))
print('MTP blocks in IQ and QK:',[len([x for x in info[k]['tensors'] if x.startswith('blk.40.')]) for k in info])
Path('metadata-sha256.json').write_text(json.dumps(out,indent=2))

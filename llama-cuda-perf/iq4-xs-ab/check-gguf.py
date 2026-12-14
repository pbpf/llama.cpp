from pathlib import Path
import sys,collections,hashlib,json
sys.path.insert(0,str(Path('../llama.cpp-qwen4-1660ti/gguf-py').resolve()))
import gguf
result={}
for typ,folder in [('Q4_K_M',Path('/opt/llama/models')),('IQ4_XS',Path('../..').resolve())]:
    ts={}
    record=[]
    for n in (1,2):
        f=folder/f'Qwen4-35B-A3B-UD-{typ}-{n:05d}-of-00002.gguf'
        r=gguf.GGUFReader(str(f),'r')
        def get(name):
            return r.get_field(name).contents() if r.get_field(name) else None
        meta={k:get(k) for k in ['general.name','general.architecture','general.file_type','split.no','split.count','split.tensors.count','qwen4exp.block_count','qwen4exp.expert_count','qwen4exp.expert_used_count']}
        assert get('split.no')==n-1 and get('split.count')==2
        for t in r.tensors:
            assert t.name not in ts and t.data_offset+t.n_bytes<=f.stat().st_size
            ts[t.name]=[list(map(int,t.shape)),t.tensor_type.name,int(t.n_bytes)]
        print(f.name, len(r.tensors),f.stat().st_size,max(t.data_offset+t.n_bytes for t in r.tensors),meta,flush=True)
        record.append(dict(path=str(f),meta=meta,bytes=f.stat().st_size))
        del r
    assert len(ts)==record[0]['meta']['split.tensors.count']
    experts={k:v for k,v in ts.items() if '_exps.' in k and not k.startswith('blk.40.')}
    print(typ,'total',len(ts),'experts',collections.Counter(v[1] for v in experts.values()),'MiB',sum(v[2] for v in experts.values())/2**20,flush=True)
    result[typ]=dict(shards=record,tensors=ts)
a,b=(k['tensors'] for k in result.values())
print('names different',len(set(a)^set(b)), 'shape changes',sum(a[k][0]!=b[k][0] for k in a.keys()&b.keys()),'type changes',collections.Counter((a[k][1],b[k][1]) for k in a.keys()&b.keys() if a[k][1]!=b[k][1]))
Path('metadata.json').write_text(json.dumps(result,ensure_ascii=False))

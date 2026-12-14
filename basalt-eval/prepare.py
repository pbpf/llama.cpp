"""Read only tensor metadata and the existing traces. Rebuild the CPU expert lists."""
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
from collections import Counter
import sys,struct
sys.path.insert(0,'upstream/tools')
from gguf_reader import GGUFFile
model=Path('/opt/llama/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf')
lab=Path('../llama-cuda-perf')
spec=spec_from_file_location('tune',lab/'source/scripts/moe-cache-tune.py')
sim=module_from_spec(spec)
spec.loader.exec_module(sim)
orig=sim.ClassLRU
g=GGUFFile(model)
T={t.name:t for t in g.tensors}
assert g.metadata['general.architecture']=='qwen4exp'
assert g.metadata['qwen4exp.block_count']==41 and g.metadata['qwen4exp.nextn_predict_layers']==1
sizes=[]
with open('layers.txt','w') as out:
    for i in range(40):
        ts=[T[f'blk.{i}.ffn_{part}_exps.weight'] for part in ['gate','up','down']]
        assert ts[0].shape==ts[1].shape==[2048,512,256] and ts[2].shape==[512,2048,256]
        assert ts[0].type_id==ts[1].type_id
        print(i,*[t.type_id for t in ts],*[g.data_start+t.offset for t in ts],*[t.expected_bytes()//256 for t in ts],file=out)
        sizes.append(sum(t.expected_bytes()//256 for t in ts))
print('total expert bytes',sum(sizes)*256)
needed=set()
for scenario,trace in [('copy','tg-route-copy'),('original','tg-route-original'),('sampling','tg-route-sampling'),('long','tg35-k-scales-long')]:
    recorded=sim.read_trace(lab/f'results/{trace}.routes')
    omit=sim.trace_tokens(recorded)-191
    rows=[]
    pos=0
    class Track(orig):
        def plan(self,il,ids,n_used,n_zero,n_cpu):
            global pos
            if il==0: pos+=len(ids)//n_used
            uploaded,cpu=super().plan(il,ids,n_used,n_zero,n_cpu)
            if pos>omit:
                assert il==len(rows)%40 and len(ids)==n_used==8
                active=[e if self.slot_map[il][e]>=self.n_slots else -1 for e in ids]
                assert sum(e>=0 for e in active)==cpu
                needed.update((il,e) for e in active if e>=0)
                rows.append(active)
            return uploaded,cpu
    sim.ClassLRU=Track
    _,cpu_gib=sim.replay(recorded,896,0.9,omit)
    assert len(rows)==40*191
    total=sum(sizes[i%40]*sum(e>=0 for e in row) for i,row in enumerate(rows))
    assert abs(total/191/(2**30)-cpu_gib)<1e-7
    print(scenario,len(rows),round(total/191/1e6,3),'MB/step',sorted(Counter(sum(e>=0 for e in row) for row in rows).items()))
    Path(scenario+'.ids').write_bytes(b''.join(struct.pack('<8i',*r) for r in rows))
print(len(needed),'active experts',round(sum(sizes[i] for i,e in needed)/2**30,3),'GiB')

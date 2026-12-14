from pathlib import Path
from gguf import GGUFReader
for p in list(Path('../..').glob('Qwen4-35B-A3B-UD-Q4_K_M*.gguf'))+sorted(Path('/opt/llama/models').glob('*Qwen4-35B-A3B*.gguf')):
 print(p,flush=True)
 r=GGUFReader(p)
 print({n:f.contents() for n,f in r.fields.items() if n.startswith(('general.name','general.architecture','general.url','general.source','general.quantized_by','split')) or 'nextn' in n or 'mtp' in n})
 print(len(r.tensors),r.tensors[0].name,r.tensors[-1].name)
 print('blk.40',sum(t.name.startswith('blk.40.') for t in r.tensors),'nextn:',[(t.name,t.tensor_type.name,tuple(map(int,t.shape))) for t in r.tensors if 'nextn' in t.name or 'mtp' in t.name][:16],flush=True)

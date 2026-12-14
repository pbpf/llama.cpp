"""Compare independent packages with the actual symlink destinations and the live router."""
from pathlib import Path
import json,hashlib,subprocess
root=Path(__file__).resolve().parent
lab=root.parent
def sha(f):
    with f.open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()
def cmd(*args):
    return subprocess.check_output(args,text=True).strip()
prod=Path('/opt/llama/bin/llama-server').resolve().parents[1]
a,b,c=[lab/t for t in ('tg-k-scales','tg-adaptive-rank','tg-adaptive-pair')]
print('Installed package',prod)
files=[Path('bin/llama-server')]+[p.relative_to(a) for p in sorted((a/'lib').glob('*.so*')) if not p.is_symlink()]
for rel in files:
    p,base,one,two=[sha(d/rel) for d in (prod,a,b,c)]
    assert p==base,(p,base)
    if rel.name!='libllama.so.1.1.1':assert p==one==two
    else:
        assert p==sha(lab/'tg-adaptive-control'/rel)
        assert len({p,one,two})==3
    print(rel,p,one,two)
for build,study in [(b,lab/'tg-rank-study'),(c,root)]:
    lib=build/'lib/libllama.so.1.1.1'
    assert sha(lib) in (study/'build-final.log').read_text()
    assert sha(study/'llama-moe-cache.cpp')==sha(study/'obj'/build.name/'llama-moe-cache.cpp')
    assert sha(study/'adaptive.patch')==sha(study/'obj'/build.name/'policy.patch')
    subprocess.run(['git','-C',str(study/'reference'),'apply','--check',str(study/'adaptive.patch')],check=True)
    assert not any(w in (study/'obj'/build.name/'ldd.txt').read_text() for w in ['/opt/llama/lib/','/opt/MATLAB/','not found'])
    print(build.name,'lib/source/patch/ldd verified')
pid=cmd('systemctl','--user','show','llama-vision.service','-p','MainPID','--value')
assert pid=='1433'
prod_env=dict(s.split('=',1) for s in Path(f'/proc/{pid}/environ').read_bytes().decode().split('\x00') if '=' in s)
tuning=json.loads((lab/'deploy-tg-direct-dma/verify-production.json').read_text())['tuning_environment']
assert all(prod_env.get(k)==v for k,v in tuning.items())
assert 'LLAMA_MOE_CACHE_ADAPTIVE' not in prod_env
ini=Path('/opt/llama/model.ini')
assert sha(ini)=='6e779e75b4dda5feac58e06a5685a8f7c1ca6469e61db59593fae232464800c3'
block=ini.read_text().split('[Qwen4-35B-A3B-text-think]')[1].split('\n\n')[0]
print('Service PID',pid,'model.ini SHA256',sha(ini))
for line in block.splitlines():
    if ' = ' not in line:continue
    name,v=line.split(' = ',1)
    if name=='model':continue
    arg='--'+name
    for grp in ['core-A3','screen-A2']:
        command=json.loads(Path(grp+'.runtime.json').read_text())['command']
        if grp=='screen-A2' and name in ('batch-size','ubatch-size','spec-type'):continue
        assert arg in command and (v=='on' or command[command.index(arg)+1]==v),line
print('Preset and runtime tuning verified')
expected=['/home/benchmark/Download/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf','/opt/llama/models/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf']
paths=sorted((root/'model').glob('*.gguf'))
assert [str(p.resolve()) for p in paths]==expected
for path,ident,size in zip(paths,[36024748,3407997],[23664328800,11520258240]):
    st=path.stat()
    assert st.st_ino==ident and st.st_size==size
    print(path.resolve(),st.st_size,st.st_ino,st.st_mtime_ns)
assert 'changed count 30 outside MTP block []' in Path('changed-tensors.txt').read_text()
print(cmd('curl','--noproxy','*','-fsS','--max-time','3','http://127.0.0.1:8081/health'))

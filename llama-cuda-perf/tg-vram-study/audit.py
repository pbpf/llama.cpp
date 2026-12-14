from pathlib import Path
from compare import score, ref
import json, subprocess, hashlib, sys, csv, statistics, re
from urllib.request import build_opener, ProxyHandler
here=Path(__file__).resolve().parent
lab=here.parent
base=lab/'tg-adaptive-rank'
installed=Path('/opt/llama/bin/llama-server').resolve().parents[1]
assert installed.name=='7de1119-tg-adaptive-rank'
def same(x,y):
    if not (x.is_file() and y.is_file()): raise OSError(str((x,y)))
    subprocess.run(['cmp','--',str(x),str(y)],check=True)
def sha(x):
    return hashlib.sha256(x.read_bytes()).hexdigest()
private=lab/'tg-vram-stream'
for f in ['bin/llama-server']+[str(Path('lib')/p.name) for p in (base/'lib').glob('*.so') if p.is_symlink()]:
    same(base/f,installed/f)
    if f not in ('lib/libllama.so','lib/libggml-base.so'):
        same(base/f,private/f)
    elif f.endswith('libllama.so'): same(lab/'tg-vram-sham'/f,base/f)
    else:same(lab/'tg-vram-control'/f,base/f)
for p in ['bin/llama-server','lib/libggml-base.so','lib/libllama.so','lib/libggml-cuda.so','lib/libggml-cpu.so']:
    print('SHA256',p,sha(private/p))
for name in sys.argv[1:]:
    rec=score(name)
    assert rec['matched']==4
    run=json.loads((here/(name+'.runtime.json')).read_text())
    env=run['env']
    cmd=run['command']
    assert cmd[cmd.index('--flash-attn')+1]=='on' and '--backend-sampling' in cmd and '--kv-unified' in cmd
    for key, val in {'GGML_CPU_SINGLE_TOKEN_EXPERT_THREADS':'8','GGML_CPU_EXPERT_PREFETCH_ROWS':'8','GGML_CUDA_REGISTER_HOST':'1','GGML_CPU_FUSE_SINGLE_TOKEN_EXPERTS':'1','LLAMA_MOE_CACHE_OVERLAP_SHARED':'1'}.items():
        assert env[key]==val
    if name.startswith('poll'):
        value=re.match('poll([0-9]+)',name).group(1)
        assert cmd[cmd.index('--poll')+1]==cmd[cmd.index('--poll-batch')+1]==value
        assert rec['batch_threads']=='8'
    if not name.startswith('spin'):
        assert 'GOMP_SPINCOUNT' not in env
    assert name.startswith('pin')==rec['pin_decode']
    for line in Path(name+'.responses.jsonl').read_text().splitlines():
        record=json.loads(line)
        r=record['response']
        digest=hashlib.sha256(json.dumps(r.get('choices',r.get('content')),sort_keys=True).encode()).hexdigest()
        assert digest==ref[record['case']]['output']
    assert len(Path(name+'.responses.jsonl').read_text().splitlines())==4
    package=Path(run['command'][0]).resolve().parents[1]
    assert all(Path(p).is_relative_to(package/'lib') for p in run['libs'] if Path(p).name.startswith(('libllama','libggml','libmtmd')))
    assert any('/usr/local/cuda-13.0/' in p for p in run['libs'])
    assert all(k not in env for k in ('LD_LIBRARY_PATH','LD_PRELOAD','TG_FIXED_INPUT','LLAMA_MOE_CACHE_TRACE'))
    if package==private:
        assert rec['prefetched_MiB']>0
        assert env['LLAMA_MOE_PREFETCH_MIB']=='32'
    print('PASS',name,package.name,rec['weight'],rec['pp'],rec['tg'],rec['free'],rec['matched'])
out=subprocess.check_output(['bash','record.sh'],cwd=here)
(here/'after.txt').write_bytes(out)
assert out==(here/'before.txt').read_bytes()
opener=build_opener(ProxyHandler({}))
with opener.open('http://127.0.0.1:8081/health',timeout=5) as f:
    assert json.load(f)['status']=='ok'
print('Live router healthy, PID, restart count, service, INI, installed binary and libraries, model metadata and source diff unchanged.')

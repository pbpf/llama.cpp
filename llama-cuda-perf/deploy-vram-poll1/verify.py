"""Production smoke check, three chat prompts and one 16k-token completion against the private run."""
import csv,sys,subprocess,json,os,time,hashlib
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request
from urllib.parse import urlencode
here=Path(__file__).resolve().parent
lab=here.parent
sys.path.insert(0,str(lab/'tg-rank-new'))
import benchmark as bench
def check(cond,msg):
    if not cond:raise RuntimeError(msg)
def pid():
    return int(subprocess.check_output(['systemctl','--user','show','llama-vision.service','-p','MainPID','--value'],text=True))
def request(path,body=None,timeout=10):
    return bench.request(8081,path,body,timeout=timeout)
def models():
    return request('v1/models')['data']
def audit(p):
    proc=Path('/proc')/str(p)
    check((proc/'exe').resolve()==release/'bin/llama-server',f'wrong binary {p}')
    environ=(proc/'environ').read_bytes().decode().split('\x00')
    check(all(k+'='+v in environ for k,v in expected.items()),f'tuning missing on {p}')
    check(not any(k.startswith(('LLAMA_MOE_CACHE_TRACE=','TG_FIXED_INPUT=','LD_PRELOAD=')) for k in environ),'benchmark override in production')
    libs=bench.verify_libraries(SimpleNamespace(pid=p),release/'bin/llama-server')
    check(str(release/'lib/libllama.so.1') in libs,'rank library missing')
    check(any(l.startswith('/usr/local/cuda-13.0/') and 'libcudart' in l for l in libs),'CUDA path')
    for lib in libs:
        if Path(lib).name.startswith(('libllama','libggml','libmtmd')):check(Path(lib).parent==release/'lib' and not Path(lib).is_symlink(),lib)
    return libs
def children(pid):
    current=set()
    for task in Path('/proc',str(pid),'task').iterdir():
        try:current.update(int(child) for child in (task/'children').read_text().split())
        except FileNotFoundError:continue
    return [c for c in current if Path('/proc',str(c),'exe').resolve()==release/'bin/llama-server']
def statuses():
    return {m['id']:m['status']['value'] for m in models()}
def unload_if_idle():
    if [m for m,s in statuses().items() if s!='unloaded']==[alias]:
        slots=request('slots?'+urlencode({'model':alias}))
        if slots and all(not slot['is_processing'] for slot in slots):
            request('models/unload',{'model':alias},timeout=30)
            for _ in range(80):
                if statuses()[alias]=='unloaded': break
                time.sleep(.25)
router=pid()
release=Path('/opt/llama')
expected=json.loads((lab/'deploy-tg-direct-dma/verify-production.json').read_text())['tuning_environment']
expected.update(LLAMA_MOE_CACHE_ADAPTIVE='1',GGML_COMPACT_INDEXER='1',LLAMA_MOE_PREFETCH_MIB='32')
alias=bench.ALIAS
report=dict(router_pid=router,release=str(release),tuning=expected,router_libs=audit(router),model=alias)
check(request('health')['status']=='ok','health failed')
with bench.OPENER.open(Request('http://127.0.0.1:8081/',headers={'Accept':'text/html','Accept-Encoding':'gzip'}),timeout=6) as resp:
    check(resp.status==200 and resp.headers.get_content_type()=='text/html','web UI')
    report['web_ui']=resp.status
check(all(s=='unloaded' for s in statuses().values()),'model busy, do not disrupt')
report['reference']='../tg-vram-study/benchmarks.jsonl, poll1-new2'
records={r['case']:dict(prompts=r['timings']['prompt_n'], output=r['output_sha256']) for r in map(json.loads,(here/'../tg-vram-study/benchmarks.jsonl').read_text().splitlines()) if r['label']=='poll1-new2'}
check(len(records)==4,'incomplete reference data')
report['tests']=[]
try:
    reply=request('completion',dict(model=alias,prompt='Count to eight using short words.',n_predict=16,temperature=0,cache_prompt=False,ignore_eos=True),timeout=180)
    check(reply['timings']['predicted_n']==16,'warmup')
    worker,=children(router)
    report.update(worker_pid=worker,worker_libs=audit(worker))
    proc=Path('/proc')/str(worker)
    files=sorted({line.split()[-1] for line in (proc/'maps').read_text().splitlines() if line.endswith('.gguf')})
    check(files==[f'/opt/llama/models/Qwen4-35B-A3B-UD-Q4_K_M-{n:05d}-of-00002.gguf' for n in [1,2]],files)
    args=(proc/'cmdline').read_bytes().decode().strip('\x00').split('\x00')
    for opt,value in {'--ctx-size':'131072','--spec-type':'none','--moe-cache-mib':'896','--poll':'1','--poll-batch':'1','--threads-batch':'8','--ubatch-size':'512','--batch-size':'2048','--cache-type-k':'q8_0','--cache-type-v':'q8_0','--moe-cache-cpu-share':'0.9','--threads':'8','--model':files[0]}.items():
        check(args[args.index(opt)+1]==value,opt)
    report.update(weights=files,worker_command=args)
    print('Worker, models, CUDA, active policy and preset verified',worker,flush=True)
    worker_port=int(args[args.index('--port')+1])
    for name in ['copy','original','sampling','long16384']:
        if name=='long16384':
            path,payload=bench.long_case(worker_port,16384,192)
        else:
            path,payload=bench.chat_case(name,192)
        payload['model']=alias
        r=request(path,payload,timeout=300)
        t=r['timings']
        check(t['predicted_n']==192 and t['prompt_n']==int(records[name]['prompts']) and t.get('draft_n',0)==0 and t['cache_n']==0,name)
        digest=hashlib.sha256(json.dumps(r.get('choices',r.get('content')),sort_keys=True).encode()).hexdigest()
        same=digest==records[name]['output']
        report['tests'].append(dict(case=name,timings=t,output_sha256=digest,same_as_rank=same))
        print(name,'PP',round(t['prompt_per_second'],2),'TG',round(t['predicted_per_second'],2),'matches rank output',same,flush=True)
finally:
    try:unload_if_idle()
    finally:
        report['states']=statuses()
        report['health']=request('health')['status']
        (here/'verify-production.json').write_text(json.dumps(report,indent=2)+'\n')
check(pid()==router and report['health']=='ok','health after test')
check(len(report['tests'])==4,'missing test')
check(all(m['same_as_rank'] for m in report['tests']),'output comparison')
print(report['states'],flush=True)

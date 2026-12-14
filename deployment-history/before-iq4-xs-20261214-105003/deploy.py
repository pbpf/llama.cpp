"""Install or revert the IQ4_XS preset. Retain both pairs of GGUF files."""
import datetime, fcntl, hashlib, json, os, shutil, stat, subprocess, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode
from urllib.request import Request
from urllib.error import HTTPError
import benchmark as b
from check_router import presets
here=Path(__file__).resolve().parent
os.chdir(here)
os.umask(0o077)
if not __debug__:raise SystemExit('Safety checks require standard Python without -O')
service='llama-vision.service'
base=Path.home()/'.config/systemd/user'
dropname='90-qwen4-iq4-xs.conf'
dropdir=base/(service+'.d'); drop=dropdir/dropname
opt=Path('/opt/llama')
binary=opt/'bin/llama-server'
ini=opt/'model.ini'
alias=b.ALIAS
previous=here/'previous'
def log(*args):print(datetime.datetime.now().isoformat(timespec='seconds'),*args,flush=True)
def read(n):return json.loads(Path(n).read_text())
def check(ok,message):
    if not ok:raise RuntimeError(message)
def run(*args):
    return subprocess.run(list(map(str,args)),text=True,check=True,stdout=subprocess.PIPE,timeout=140).stdout.strip()
def system(*args):return run('systemctl','--user',*args)
def property_value(k):return system('show',service,'-p',k,'--value')
def request(path,body=None,timeout=8):return b.request(8081,path,body,timeout=timeout)
def states():return {r['id']:r['status']['value'] for r in request('v1/models')['data']}
def proc(pid):return Path('/proc',str(pid))
def saved_name(variant):return 'model.ini.new' if variant=='new' else 'previous/model.ini'
def samefile(x,y):return x.is_file() and not x.is_symlink() and x.read_bytes()==y.read_bytes()
def weights(variant):
    return [Path(r['src']) if variant=='old' else opt/'lib/llama.cpp/models'/r['name'] for r in read('Q4_K_M.json' if variant=='old' else 'IQ4_XS.json')]
def check_weights(variant,digest=False):
    records=read('Q4_K_M.json' if variant=='old' else 'IQ4_XS.json')
    check(len(records)==2,'invalid shard count')
    for f,r in zip(weights(variant),records):
        x=f.stat()
        check(f==f.resolve() and stat.S_ISREG(x.st_mode) and x.st_size==r['bytes'] and x.st_nlink==1,'wrong type/size/name: '+str(f))
        if variant=='old':
            check([x.st_dev,x.st_ino,x.st_size,x.st_mtime_ns]==r['origin'],'Q4_K_M changed: '+str(f))
        else:
            check(x.st_dev==opt.stat().st_dev and x.st_ino==r['dest_ino'] and x.st_dev!=r['origin'][0],'IQ4_XS is not the independent installed copy')
        if digest:
            with f.open('rb',buffering=0) as stream:
                check(hashlib.file_digest(stream,'sha256').hexdigest()==r['sha256'],'digest mismatch: '+str(f))
            log('SHA256 matched',f)
def config_ok(variant):
    check(samefile(ini,Path(saved_name(variant))),'unexpected model.ini')
    check(samefile(base/service,previous/service),'base unit changed')
    prev={p.name:p for p in (previous/(service+'.d')).glob('*.conf')}
    if variant=='new':prev[dropname]=Path(dropname)
    check(set(prev)=={p.name for p in dropdir.glob('*.conf')},'unexpected systemd drop-ins')
    check(all(samefile(dropdir/k,v) for k,v in prev.items()),'drop-in content changed')
def idle():
    active={k:v for k,v in states().items() if v!='unloaded'}
    if not active:return True
    if active!={alias:'loaded'}:return False
    slots=request('slots?'+urlencode({'model':alias}))
    return len(slots)>0 and all(t['is_processing'] is False for t in slots)
def wait_idle(limit=450):
    deadline=time.monotonic()+limit
    consecutive=0
    while time.monotonic()<deadline:
        if idle():
            consecutive+=1
            if consecutive>=3:return
        else:
            consecutive=0
            log('Waiting for idle slots')
        time.sleep(1 if consecutive else 5)
    raise TimeoutError('Router in use, no deployment attempted')
def fsync_dir(d):
    fd=os.open(d,os.O_DIRECTORY|os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def write_conf(variant):
    check(property_value('ActiveState') in ('inactive','failed'),'service must be stopped')
    data=Path(saved_name(variant)).read_bytes()
    with ini.open('r+b') as f:
        check(f.write(data)==len(data),'partial ini write')
        f.truncate();f.flush();os.fsync(f.fileno())
    if variant=='new':
        with tempfile.NamedTemporaryFile(dir=dropdir,prefix='.iq4-xs-',delete=False) as tmp:
            tmp.write(Path(dropname).read_bytes());tmp.flush();os.fchmod(tmp.fileno(),0o644);os.fsync(tmp.fileno())
        os.replace(tmp.name,drop)
    elif drop.exists():
        check(samefile(drop,Path(dropname)),'unexpected drop-in content')
        drop.unlink()
    fsync_dir(dropdir)
    config_ok(variant)
def start(variant):
    system('daemon-reload')
    system('start',service)
    deadline=time.monotonic()+55
    while time.monotonic()<deadline:
        try:
            if request('health',timeout=2).get('status')=='ok':break
        except OSError:pass
        time.sleep(.35)
    else:raise RuntimeError('HTTP health check failed')
    check(presets(8081)==read('presets.'+variant+'.json'),'unexpected active presets')
    log('Router ready',property_value('MainPID'),variant)
    statuses=states()
    if statuses.get(alias)=='unloaded' and all(v=='unloaded' for v in statuses.values()):
        result=request('models/load',{'model':alias},timeout=500)
        check(result.get('success'),'loading failed')
    deadline=time.monotonic()+510
    while time.monotonic()<deadline:
        status=states().get(alias)
        if status=='loaded':break
        if status not in ('loading','unloaded'):raise RuntimeError('Unexpected load state '+str(status))
        time.sleep(.4)
    else:raise RuntimeError('Model load timed out')
    log('Model loaded',alias,variant)
def children(pid):
    procs=set()
    for t in (proc(pid)/'task').iterdir():
        try:procs.update(int(c) for c in (t/'children').read_text().split())
        except FileNotFoundError:pass
    return [p for p in procs if (proc(p)/'exe').resolve()==binary]
def inspect(pid):
    p=proc(pid); ref=read('reference-runtime.json')
    check((p/'exe').resolve()==binary,'unexpected executable')
    libs=b.verify_libraries(SimpleNamespace(pid=pid),binary)
    check(libs==ref['libs'],'wrong shared libraries')
    environ=dict(v.split('=',1) for v in (p/'environ').read_text().strip('\0').split('\0') if '=' in v)
    opts={k:v for k,v in ref['env'].items() if k.startswith(('GGML_','LLAMA_'))}
    check(all(environ.get(k)==v for k,v in opts.items()),'tuning env mismatch')
    check(not set(environ)&{'LD_LIBRARY_PATH','LD_PRELOAD','LD_AUDIT','CUDA_HOME','CUDA_PATH','CUDA_ROOT','CUDAToolkit_ROOT','LLAMA_ARG_MODEL','LLAMA_ARG_REASONING','LLAMA_ARG_THINK_BUDGET','TG_FIXED_INPUT'},'unexpected runtime overrides')
    return dict(pid=pid,libs=libs,tuning=opts)
def verify(variant,smoke=True):
    config_ok(variant)
    check(property_value('ActiveState')=='active' and property_value('NeedDaemonReload')=='no','active service')
    check((str(drop) in property_value('DropInPaths'))==(variant=='new'),'drop-in not applied')
    pid=int(property_value('MainPID'))
    check(presets(8081)==read('presets.'+variant+'.json'),'preset mismatch')
    report={'variant':variant,'router':inspect(pid),'alias':alias,'state':states()}
    check(report['state'][alias]=='loaded','model is not loaded')
    with b.OPENER.open(Request('http://127.0.0.1:8081/',headers={'Accept':'text/html','Accept-Encoding':'gzip'}),timeout=8) as response:
        check(response.status==200 and response.headers.get_content_type()=='text/html','Web UI')
        report['web_ui']=response.status
    worker,=children(pid)
    report['worker']=inspect(worker)
    p=proc(worker)
    files=sorted(set(line.split()[-1] for line in (p/'maps').read_text().splitlines() if line.endswith('.gguf')))
    check(files==list(map(str,weights(variant))),'wrong model files mapped '+str(files))
    args=(p/'cmdline').read_text().strip('\0').split('\0')
    expect={'--model':files[0],'--alias':alias,'--temperature':'0.7','--top-k':'20','--top-p':'0.95','--n-predict':'16384','--ctx-size':'131072','--batch-size':'2048','--ubatch-size':'512','--parallel':'1','--spec-type':'none','--moe-cache-mib':'896','--moe-cache-cpu-share':'0.9','--threads':'8','--threads-batch':'8','--poll':'1','--poll-batch':'1','--cache-type-k':'q8_0','--cache-type-v':'q8_0'}
    if variant=='new':expect['--reasoning']='on'
    for k,v in expect.items():check(args[args.index(k)+1]==v,k+' not set correctly')
    check(all(k in args for k in ('--jinja','--backend-sampling','--cpu-moe','--agent','--kv-unified')),'worker flag missing')
    report.update(mapped_weights=files,worker_command=args)
    log('Worker',worker,'loaded both verified shards, CUDA and tuning checked')
    if smoke:
        x=read('smoke.json')
        if not idle():
            log('Waiting for existing request before verification')
            wait_idle()
        res=request('v1/chat/completions',x['body'],timeout=600)
        a=res['choices'][0];msg=a['message']
        result=(msg.get('content') or '').strip()
        report['smoke']={'finish':a['finish_reason'],'has_reasoning':bool((msg.get('reasoning_content') or '').strip()),'answer':result,'usage':res['usage']}
        check(a['finish_reason']=='stop' and report['smoke']['has_reasoning'],'missing reasoning or final stop')
        check(json.loads(result)==x['reference'],'unexpected smoke answer')
        log('Chat passed with default reasoning, stop and expected JSON',result)
    report['health']=request('health')['status']
    report['restarts']=property_value('NRestarts')
    check(int(property_value('MainPID'))==pid and worker in children(pid) and report['health']=='ok','unexpected restart')
    Path('verify-'+variant+'.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    log('Verified',variant,'health',report['health'],'UI',report['web_ui'],'restarts',report['restarts'])
def acquire(f):
    handle=f.open('a')
    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return handle
def main(action):
    check(action in ('apply','rollback','verify','preflight'),'action')
    if action=='verify':return verify('new')
    if action=='preflight':
        config_ok('old')
        check(presets(8081)==read('presets.old.json'),'original preset mismatch')
        original=int(property_value('MainPID'))
        for p in [original,*children(original)]:inspect(p)
        log('Preflight OK',states(),idle())
        return
    installation=acquire(Path.home()/'.local/state/llama.cpp/install.lock')
    study=Path.home()/'Download/llama-cuda-perf/tg-vram-study'
    bench=acquire(study/'bench.lock') if study.is_dir() else None
    check(Path('ready').is_file(),'transfer incomplete')
    old,new=('old','new') if action=='apply' else ('new','old')
    config_ok(old)
    check(presets(8081)==read('presets.'+old+'.json'),'active presets changed')
    if action=='apply':
        saved=Path(Path('backup.path').read_text().strip())
        check(samefile(saved/'SHA256SUMS',Path('backup.sha256')),'missing backup manifest')
        for r in read('Q4_K_M.json'):
            f=saved/'models'/r['name']
            check(f.stat().st_ino==r['dest_ino'] and f.stat().st_size==r['bytes'] and not f.is_symlink(),'backup mismatch')
    check_weights(old)
    check_weights(new,digest=True)
    if states().get(alias)=='loaded':verify(old,smoke=False)
    wait_idle()
    config_ok(old)
    log('Idle, changing preset from',old,'to',new)
    system('stop',service)
    try:
        write_conf(new)
        start(new)
        verify(new)
    except BaseException:
        log('Activation failed. Restoring',old)
        system('stop',service)
        write_conf(old)
        start(old)
        verify(old,smoke=False)
        raise
    log('DONE',action)
if __name__=='__main__':main(sys.argv[1])

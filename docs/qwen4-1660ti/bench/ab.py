"""Headless, isolated 16K test. Only run on the local 8081 deployment with idle-unload permission."""
import os,sys,time,signal,hashlib,json,subprocess,threading,tempfile,resource,re,fcntl,contextlib
from pathlib import Path
from urllib.error import URLError,HTTPError
from benchmark import request,port_number,verify_libraries,clean_environment,ALIAS,MODEL,chat_case,long_case
D=Path(__file__).resolve().parent.parent
LOG=D/'logs'
SP=Path.home()/'.cache/pi-qwen4'
SMI='/usr/local/bin/nvidia-smi'
def log(*args):
 print(time.strftime('%F %T'),*args,flush=True)
def catalog():
 return {x['id']:x['status']['value'] for x in request(8081,'models',timeout=3)['data'] if x['status']['value']!='unloaded'}
def state():
 return request(8081,'slots?model='+ALIAS,timeout=4)
def action(op,**kw):
 return request(8081,op,dict(kw,model=ALIAS),timeout=90)
def idle(s):
 return len(s)==1 and s[0]['id']==0 and s[0]['is_processing'] is False
def gpu():
 return list(map(int,subprocess.check_output([SMI,'--query-gpu=memory.used,memory.free,temperature.gpu','--format=csv,noheader,nounits'],timeout=6).decode().strip().split(',')))
def wait_free():
 for _ in range(140):
  if catalog():raise RuntimeError("router has work")
  used,free,temp=gpu()
  if used < 160 and free>5730:return
  time.sleep(.25)
 raise RuntimeError("GPU memory still occupied")
def restore(snap,n):
 for i in range(120):
  active=catalog()
  if active and set(active)!={ALIAS}:
   time.sleep(2);continue
  if not active:
   log('restoring model');action('models/load');time.sleep(.5);continue
  if active[ALIAS]=='loaded':
   s=state()
   if snap and n>0:
    if not idle(s) or s[0].get('n_prompt_tokens',0)>0:
     log('Production slot in use. Preserving active slot instead of overwriting.');return False
    r=action('slots/0?action=restore',filename=snap.name)
    assert r['n_restored']==n,(r.get('n_restored'),n)
    log('restored prior idle slot',n)
   assert catalog()=={ALIAS:'loaded'}
   log('8081 ready',catalog(),gpu())
   return True
  time.sleep(1)
 raise RuntimeError('Production restore timeout')
@contextlib.contextmanager
def exclusive():
 lock=(LOG/'bench.lock').open('a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if catalog()!={ALIAS:'loaded'}:raise RuntimeError('Expected only Qwen4 loaded')
 s=state()
 if not idle(s):raise RuntimeError('Busy slot')
 task=s[0].get('id_task')
 for _ in range(3):
  time.sleep(1);s=state()
  if not idle(s) or s[0].get('id_task')!=task:raise RuntimeError('Activity on 8081')
 snap=None;n=0;removed=False
 try:
  if s[0].get('n_prompt_tokens',0)>0 or task is None:
   snap=SP/('llama-ab-'+os.urandom(12).hex()+'.bin')
   saved=action('slots/0?action=save',filename=snap.name)
   n=saved['n_saved']
   assert snap.is_file() and n>=0 and snap.stat().st_size==saved['n_written']
   snap.chmod(0o600)
   log('saved prior idle slot',n)
  s=state()
  if not idle(s) or s[0].get('id_task')!=task or catalog()!={ALIAS:'loaded'}:raise RuntimeError('New work before unload')
  removed=True
  action('models/unload')
  for i in range(120):
   if not catalog():break
   time.sleep(.3)
  wait_free()
  log('idle model unloaded, router online',gpu())
  yield
 finally:
  if removed:
   for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):signal.signal(sig,signal.SIG_IGN)
   for attempt in range(3):
    try:
     ok=restore(snap,n)
     if ok and snap:snap.unlink(missing_ok=True)
     break
    except Exception as e:
     log('restore retry',repr(e))
     if attempt==2:raise
     time.sleep(2)
  elif snap:snap.unlink(missing_ok=True)
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def measure(port,name):
 mode='long' if name=='long16384' else 'chat'
 endpoint,body=long_case(port,16384,192) if mode=='long' else chat_case(name,192)
 t0=time.monotonic()
 try:r=request(port,endpoint,body,timeout=245)
 except HTTPError as e:
  log('server error',e.read()[:240]);raise
 t=r['timings']
 if t['prompt_n']!={'copy':440,'original':69,'sampling':69,'long16384':16384}[name] or t['predicted_n']!=192 or t['cache_n'] or t.get('draft_n',0):
  raise RuntimeError('workload mismatch '+str(t))
 out=r.get('choices',r.get('content'))
 return dict(case=name,timings=t,seconds=time.monotonic()-t0,input_sha256=digest(body),output_sha256=digest(out),output=out)
def wait_ready(proc,port):
 for i in range(660):
  if proc.poll()!=None:raise RuntimeError('Test process exited '+str(proc.returncode))
  try:
   if request(port,'health',timeout=1).get('status')=='ok':return
  except (OSError,URLError):pass
  time.sleep(.22)
 raise RuntimeError('startup timed out')
def watch(proc,stop,abort):
 fails=0
 while not stop.wait(.25):
  try:
   if not catalog():fails=0;continue
  except Exception:
   fails+=1
   if fails<3:continue
  abort.set()
  log('router active or unavailable, yielding GPU')
  if proc.poll()==None:proc.kill()
  return
def thermal():
 f=Path('/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_total_time_ms')
 return int(f.read_text()) if f.is_file() else 0
def test(spec,abort):
 label,mode,*opts=spec.split(':')
 assert re.fullmatch('[A-Za-z0-9_-]+',label) and mode in ['A','B','F','V']
 binary=Path('/opt/llama/bin/llama-server') if mode=='A' else D/('build-stock' if mode=='B' else 'build-fusion')/'bin/llama-server'
 env=clean_environment()
 port=port_number();env['PORT']=str(port)
 extensions=dict(x.split('=',1)for x in opts)
 if label.startswith('fixed'):
  assert (D/'bench/sample-tape.so').is_file()
  env['TG_ACTUAL_SAMPLES']=str(LOG/(label+'.tokens'))
  if mode!='A':
   assert (LOG/'fixedA.tokens').stat().st_size==784*4
   env['TG_FIXED_INPUT']=str(LOG/'fixedA.tokens')
 for k,v in extensions.items():
  if not k.startswith(('LLAMA_MOE_','GGML_','QWEN4_')):raise ValueError(k)
  env[k]=v
 path=LOG/(label+'.server.log')
 gpu_path=LOG/(label+'.gpu.csv')
 out=LOG/(label+'.json')
 assert not path.exists() and binary.is_file() and Path(MODEL).is_file()
 wait_free()
 init=gpu()
 log('starting',spec,init)
 start=time.monotonic();th=thermal()
 data=dict(label=label,mode=mode,spec=spec,initial=init,results=[])
 with path.open('x') as err,gpu_path.open('x') as g:
  mon=subprocess.Popen([SMI,'--query-gpu=memory.used,clocks.sm,clocks.mem,temperature.gpu,power.draw','--format=csv,noheader,nounits','-lms','200'],stdout=g)
  proc=None;stop=threading.Event()
  try:
   launch=['/bin/bash',str(D/'bench/serve.sh'),str(binary),MODEL]
   if mode=='V':
    env['LAB_BENCHMARK']='1'
    launch[1]=str(D/'bench/serve-vision.sh')
    launch.append(str(Path(MODEL).with_name('mmproj-F16.gguf')))
   proc=subprocess.Popen(launch,env=env,cwd=D,stdout=err,stderr=err,start_new_session=True)
   w=threading.Thread(target=watch,args=(proc,stop,abort),daemon=True);w.start()
   wait_ready(proc,port)
   data.update(libs=verify_libraries(proc,binary),load_time=time.monotonic()-start,cmd=Path(f'/proc/{proc.pid}/cmdline').read_bytes().decode().split('\0')[:-1])
   data['env']={k.split('=',1)[0]:k.split('=',1)[1] for k in Path(f'/proc/{proc.pid}/environ').read_bytes().decode().split('\0') if k.startswith(('LLAMA_MOE_','GGML_','QWEN4_'))}
   maps=Path(f'/proc/{proc.pid}/maps').read_text()
   data['weights']=sorted({line.split()[-1] for line in maps.splitlines() if line.endswith('.gguf')})
   if mode=='V':
    data['modalities']=request(port,'props')['modalities']
    assert data['modalities']['vision'] and '--no-mmproj-offload' in data['cmd']
    assert str(Path(MODEL).with_name('mmproj-F16.gguf')) in data['cmd']
   assert [w for w in data['weights'] if not w.endswith('/mmproj-F16.gguf')]==[MODEL,MODEL.replace('00001-of-00002','00002-of-00002')]
   s=request(port,'slots')
   assert len(s)==1 and s[0]['n_ctx']==131072
   request(port,'completion',{'prompt':'Count to eight using short words.','n_predict':16,'temperature':0,'cache_prompt':False,'ignore_eos':True},timeout=90)
   for name in ('copy','original','sampling','long16384'):
    row=measure(port,name);data['results'].append(row)
    t=row['timings'];pp=1000*t['prompt_n']/t['prompt_ms'];tg=191000/t['predicted_ms']
    log(label,name,'PP %.3f TG %.3f'%(pp,tg),row['output_sha256'][:10])
   data.update(pp=pp,tg=tg)
  finally:
   stop.set()
   if proc:
    if proc.poll()==None:
     proc.terminate()
     try:proc.wait(timeout=10)
     except subprocess.TimeoutExpired:proc.kill();proc.wait()
    w.join(timeout=4)
   mon.terminate();mon.wait(timeout=6);g.flush();err.flush()
   data['peak']=max([int(l.split(',')[0]) for l in gpu_path.read_text().splitlines() if l.split(',')[0].isdigit()] or [0])
   data['throttle_ms']=thermal()-th
   data['log']=[l.strip() for l in path.read_text(errors='replace').splitlines() if re.search('compute buffer|MoE cache size|hit rate|prefetched|slots for|filled|reus[e]|moved [0-9]+ layers|cannot|alloc.*failed|out of memory',l,re.I)]
   out.write_text(json.dumps(data,indent=2,ensure_ascii=False))
   log(label,'peak',data['peak'],'MiB throttle_ms',data['throttle_ms'])
 if label.startswith('fixed'):
  assert (LOG/(label+'.tokens')).stat().st_size==784*4
def interrupt(*args):raise KeyboardInterrupt
if __name__=='__main__':
 os.umask(0o077)
 for sig in (signal.SIGHUP,signal.SIGTERM):signal.signal(sig,interrupt)
 resource.setrlimit(resource.RLIMIT_CORE,(0,0))
 assert len(sys.argv)>1
 abort=threading.Event()
 with exclusive():
  for index,spec in enumerate(sys.argv[1:]):
   if index and spec.startswith('r') and spec[1].isdigit():
    for _ in range(12):
     if catalog() or (LOG/'STOP').exists():abort.set();break
     time.sleep(1)
   if abort.is_set() or catalog() or (LOG/'STOP').exists():break
   try:test(spec,abort)
   except Exception as e:
    log('FAILED',spec,repr(e))
    if spec.split(':')[1]!='B' or abort.is_set():raise

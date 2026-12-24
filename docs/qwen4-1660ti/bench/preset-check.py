"""Local router integration test for the proposed preset. No files are installed."""
import os, time, sys, resource, json, signal, socket, subprocess, threading
from pathlib import Path
import vision, ab

D = ab.D
ALIAS=vision.NAME
CONFIG = D/'Qwen4-35B-A3B-think.ini.example'
PORT=vision.PORT
BINARY=vision.BINARY
URL='http://127.0.0.1:'+str(PORT)+'/'
LOG = ab.LOG / ('preset-'+time.strftime('%Y%m%d-%H%M%S')+'.server.log')

def get_model():
    return next(x for x in ab.request(PORT,'models',timeout=6)['data'] if x['id']==ALIAS)


def worker_pid(router):
    for t in Path('/proc',str(router.pid),'task').iterdir():
        try:
            children = (t/'children').read_text().split()
            for child in children:
                f = Path('/proc',child,'cmdline')
                command = f.read_bytes().decode().split('\0')[:-1]
                if ALIAS in command and '--mmproj' in command:
                    return int(child), command
        except FileNotFoundError:
            continue
    raise RuntimeError('No local image model worker found')


def shutdown(proc):
    try:
        os.killpg(proc.pid,signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid,signal.SIGKILL)
        proc.wait()
    try:
        os.killpg(proc.pid,signal.SIGKILL)
    except ProcessLookupError:
        pass


def monitor(proc, stop):
    while not stop.wait(.25):
        try:
            if not ab.catalog():
                continue
        except Exception:
            pass
        ab.log('8081 requires the GPU, stopping the test')
        try:
            os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        break


def test():
    assert CONFIG.is_file() and vision.PROJ.is_file() and BINARY.is_file()
    env=ab.clean_environment()
    for line in (D/'bench/serve-vision.sh').read_text().splitlines():
        if not line.startswith('export '): continue
        for setting in line[7:].split():
            name,val=setting.split('=',1)
            if val.startswith('"$'):
                val=val.split(':-',1)[1].split('}',1)[0]
            assert val.isdecimal(),setting
            env[name]=val
    for line in (D/'fusion-env.conf.example').read_text().splitlines():
        if line.startswith('Environment='):
            _,name,val=line.split('=',2)
            env[name]=val
    base=json.loads((ab.LOG/'r1F.json').read_text())
    assert {k:v for k,v in env.items()if k.startswith(('GGML_','LLAMA_MOE_','QWEN4_'))}==base['env']
    command=[str(BINARY),'--models-preset',str(CONFIG),'--models-max','1','--port',str(PORT),
             '--host','127.0.0.1','--jinja','--ui']
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        sock.bind(('127.0.0.1',PORT))
    result={'log':LOG.name,'id':ALIAS}
    with ab.exclusive(), LOG.open('x') as out:
        proc=mon=None
        gp=LOG.with_suffix('.gpu.csv')
        fp=gp.open('x')
        stop=threading.Event()
        try:
            mon=subprocess.Popen([ab.SMI,'--query-gpu=memory.used,temperature.gpu','--format=csv,noheader,nounits','-lms','200'],stdout=fp)
            proc=subprocess.Popen(command, env=env, cwd=D, start_new_session=True, stdout=out, stderr=out)
            watcher=threading.Thread(target=monitor,args=(proc,stop),daemon=True)
            watcher.start()
            ab.wait_ready(proc,PORT)
            state=get_model()['status']['value']
            result.update(initial=state)
            ab.log('independent router',ALIAS,state)
            result['ui']=vision.verify_ui()
            if state=='unloaded':
                ab.request(PORT,'models/load',{'model':ALIAS},timeout=120)
            for _ in range(160):
                if get_model()['status']['value']=='loaded':break
                time.sleep(.4)
            assert get_model()['status']['value']=='loaded'
            pid,cmd=worker_pid(proc)
            result['worker']=cmd
            assert '--no-mmproj-offload' in cmd and str(vision.PROJ) in cmd
            result['libs']=ab.verify_libraries(type('Worker',(),{'pid':pid}),BINARY)
            props=ab.request(PORT,'props?model='+ALIAS,timeout=8)
            result['modalities']=props['modalities']
            result['ctx']=ab.request(PORT,'slots?model='+ALIAS,timeout=8)[0]['n_ctx']
            assert result['modalities']['vision'] and result['ctx']==131072
            result['gpu']=ab.gpu()
            result['checks']=vision.check()
            large=vision.query('diagram', D/'stock/media/matmul.png', '请抄写图中反复出现的两种矩阵存储顺序的英文名称，只需给出这两个英文名称。')
            normalized=''.join(c for c in large['answer'].lower() if c.isalpha())
            large['pass']=all(word in normalized for word in ('columnmajor','rowmajor'))
            result['checks'].append(large)
            after=vision.query('after-diagram',None,'请计算 99 减 41，只回答阿拉伯数字。')
            after['pass']=after['answer'].strip('。 .')=='58'
            result['checks'].append(after)
            assert all(x['pass'] for x in result['checks'])
            ab.request(PORT,'models/unload',{'model':ALIAS},timeout=60)
            ab.log('preset validation passed')
        finally:
            stop.set()
            if proc:
                shutdown(proc)
                watcher.join(timeout=3)
            if mon:
                mon.terminate()
                mon.wait(timeout=6)
            fp.close()
            result['peak_mib']=max([int(r.split(',')[0]) for r in gp.read_text().splitlines() if r.split(',')[0].isdigit()] or [0])
            (D/'preset-check.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=='__main__':
    os.umask(0o077)
    for sig in (signal.SIGTERM,signal.SIGHUP):signal.signal(sig,ab.interrupt)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    test()

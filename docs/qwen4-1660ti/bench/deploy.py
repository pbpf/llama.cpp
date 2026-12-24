"""Deploy a verified v1.2.0 build on this host. Written for this specific backup and installation."""
from pathlib import Path
import os,sys,time,signal,json,subprocess,hashlib,shutil,fcntl,resource,contextlib,tempfile
from urllib.error import URLError, HTTPError
import ab,vision
D=ab.D
SRC=D/'install-tree'
T=Path('/opt/llama')
BASE=Path((D/'backup-location.txt').read_text().strip())
PRE=BASE/'tree'
UNIT='llama-vision.service'
SYSTEM=Path.home()/'.config/systemd/user'
DROP=SYSTEM/(UNIT+'.d')/'98-v120-fusion.conf'
OLD=ab.ALIAS
NEW=vision.NAME
vision.PORT=8081
before=json.loads((BASE/'original.json').read_text())
after=json.loads((BASE/'installed.json').read_text())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ctl(*args):
    return subprocess.run(['systemctl','--user',*args],timeout=90,text=True,capture_output=True,check=True).stdout.strip()
def verify(tree,expected):
    for key,d in expected.items():
        p=tree/key
        if not p.is_file() or p.is_symlink() or sha(p)!=d:
            raise RuntimeError('hash or file type mismatch '+str(p))
def replace(src,dst,link=None):
    tmp=dst.with_name('.'+dst.name+'.v120-'+os.urandom(5).hex())
    if link:os.link(link,tmp)
    else:shutil.copy2(src,tmp)
    os.replace(tmp,dst)
def switch(src,spec,old,back=False):
    # Existing open library descriptors remain valid. Never truncate a live binary.
    links={}
    for k in sorted(spec):
        if k=='model.ini':continue
        assert '/models/' not in k and (k.startswith('lib/') or k.startswith('bin/'))
        origin=src/k
        st=origin.stat()
        h=(st.st_dev,st.st_ino)
        replace(origin,T/k,links.get(h))
        links[h]=T/k
    # /opt/llama is root-owned, the preset itself is writable by this user.
    ini=T/'model.ini'
    assert not ini.is_symlink() and ini.is_file()
    with ini.open('r+b')as fp:
        fp.write((src/'model.ini').read_bytes())
        fp.truncate()
        fp.flush()
        os.fsync(fp.fileno())
    shutil.copystat(src/'model.ini',ini)
    for k in old.keys()-spec.keys():
        dest=T/k
        if dest.exists() and sha(dest)==old[k] and sha((SRC if back else PRE)/k)==old[k]:
            dest.unlink()
    if back:
        if DROP.exists() and sha(DROP)==sha(D/DROP.name):DROP.unlink()
    else:
        replace(D/DROP.name,DROP)
        DROP.chmod(0o644)
    verify(T,spec)
    ctl('daemon-reload')
def req(alias,path,**kwargs):
    return ab.request(8081,path,dict(kwargs,model=alias),timeout=120)
def slots(alias):
    return ab.request(8081,'slots?model='+alias,timeout=10)
def load(alias):
    ctl('start',UNIT)
    for i in range(240):
        try:
            if ab.request(8081,'health',timeout=2).get('status')=='ok':break
        except (URLError,TimeoutError,ValueError):pass
        time.sleep(.25)
    else:raise RuntimeError('router not ready')
    if alias not in ab.catalog():req(alias,'models/load')
    for i in range(160):
        if ab.catalog().get(alias)=='loaded':return
        time.sleep(.4)
    raise RuntimeError('model load timed out')
def stable(alias,tid=None):
    if ab.catalog()!={alias:'loaded'}:raise RuntimeError('Router activity')
    s=slots(alias)
    if not ab.idle(s) or (tid is not None and tid!=s[0].get('id_task')):raise RuntimeError('Slot has new activity')
    return s[0].get('id_task')
def worker(router):
    for p in Path('/proc',str(router),'task').glob('*/children'):
        try:
            for c in p.read_text().split():
                cmd=Path('/proc',c,'cmdline').read_bytes().decode().split('\0')[:-1]
                if NEW in cmd and '--mmproj' in cmd:return int(c),cmd
        except FileNotFoundError:pass
    raise RuntimeError('No matching Qwen4 worker')
def inspect_live():
    catalog={r['id']:r for r in ab.request(8081,'models')['data']}
    assert sorted(catalog)==json.loads((D/'logs/preflight-models.json').read_text())
    assert OLD in catalog[NEW]['aliases']
    master=ctl('show',UNIT,'-p','MainPID','--value')
    pid,cmd=worker(master)
    libs=ab.verify_libraries(type('W',(),{'pid':pid}),T/'bin/llama-server')
    assert Path(f'/proc/{pid}/exe').resolve()==T/'bin/llama-server'
    for p in (master,pid):
        maps=Path(f'/proc/{p}/maps').read_text()
        assert '/opt/MATLAB' not in maps and str(D) not in maps
    libs=[Path(p)for p in libs if Path(p).name.startswith(('libggml','libllama','libmtmd'))]
    assert all(p.parent==T/'lib' and sha(p)==after[str(p.relative_to(T))]for p in libs)
    env=dict(r.split('=',1)for r in Path(f'/proc/{pid}/environ').read_bytes().decode().split('\0') if r.startswith(('GGML_','LLAMA_MOE_','QWEN4_')))
    ref=json.loads((D/'logs/r1F.json').read_text())['env']
    for k,v in ref.items():assert env.get(k)==v,(k,v)
    for k,v in {'--ctx-size':'131072','--ubatch-size':'512','--moe-cache-mib':'1280','--image-max-tokens':'1024','--reasoning':'on','--mmproj':str(vision.PROJ)}.items():
        assert cmd[cmd.index(k)+1]==v,k
    assert '--no-mmproj-offload' in cmd
    props=ab.request(8081,'props?model='+NEW,timeout=8)
    assert props['modalities']['vision'] and slots(NEW)[0]['n_ctx']==131072
    aprops=ab.request(8081,'props?model='+OLD,timeout=8)
    assert aprops['modalities']['vision'] and ab.catalog()=={NEW:'loaded'}
    return dict(router_pid=master,model_pid=pid,alias=NEW,compatibility_alias=OLD,ui=vision.verify_ui(),model_count=len(catalog),
                modalities=props['modalities'],env=env,cmd=cmd,libs=list(map(str,libs)),gpu=ab.gpu())
def snapshot():
    assert ab.catalog()=={OLD:'loaded'}
    task=stable(OLD)
    for i in range(4):
        time.sleep(1)
        assert stable(OLD)==task
    path=ab.SP/('llama-upgrade-'+os.urandom(10).hex()+'.bin')
    saved=req(OLD,'slots/0?action=save',filename=path.name)
    path.chmod(0o600)
    assert path.stat().st_size==saved['n_written']
    n=saved['n_saved']
    ab.log('saved old idle slot',n)
    assert stable(OLD)==task
    return path,n
def restore(name,path,n):
    if n:
        stable(name)
        result=req(name,'slots/0?action=restore',filename=path.name)
        assert result['n_restored']==n
    ab.log('restored idle tokens',n)
def main():
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    lock=(ab.LOG/'bench.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert sys.argv[1:]==['--install'] and not DROP.exists()
    assert all(r['pass'] for r in json.loads((D/'preset-check.json').read_text())['checks'])
    verify(SRC,after);verify(PRE,before);verify(T,before)
    assert subprocess.check_output(['bash',str(D/'bench/record.sh')])==(D/'system-before.txt').read_bytes()
    assert not (ab.LOG/'STOP').exists()
    for sig in (signal.SIGTERM,signal.SIGHUP):signal.signal(sig,ab.interrupt)
    snap,n=snapshot()
    try:
        ab.log('switching to fusion')
        ctl('stop',UNIT)
        switch(SRC,after,before)
        load(NEW)
        record=inspect_live()
        ab.log('new process verified',record['router_pid'],record['model_pid'],record['gpu'])
        stable(NEW)
        record['checks']=vision.check()
        assert all(x['pass'] for x in record['checks'])
        stable(NEW)
        # Drop only the synthetic smoke-test context and restore the old idle prompt.
        restore(NEW,snap,n)
        record['restored_tokens']=n
        assert ctl('is-active',UNIT)=='active'
        record['n_restarts']=ctl('show',UNIT,'-p','NRestarts','--value')
        (D/'installed.json').write_text(json.dumps(record,indent=2,ensure_ascii=False))
        ab.log('installed and verified',NEW,ab.catalog())
    except BaseException:
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):signal.signal(sig,signal.SIG_IGN)
        ab.log('verification failed, rolling back')
        ctl('stop',UNIT)
        switch(PRE,before,after,True)
        load(OLD)
        restore(OLD,snap,n)
        ab.log('rollback complete')
        snap.unlink(missing_ok=True)
        raise
    snap.unlink(missing_ok=True)
if __name__=='__main__':main()

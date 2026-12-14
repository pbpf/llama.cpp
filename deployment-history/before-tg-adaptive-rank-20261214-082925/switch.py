"""Activate the checked release or restore the original release and first shard."""
from pathlib import Path
import argparse,signal,subprocess,os,hashlib,time,fcntl,json,uuid,sys
from urllib.request import build_opener,ProxyHandler
here=Path(__file__).resolve().parent
backup=(here/'backup').resolve() if (here/'backup').is_dir() else here
data=here
root=Path('/opt/llama')
home=Path.home()
unit='llama-vision.service'
cfg=home/'.config/systemd/user'
drop=cfg/(unit+'.d')/'70-tg-adaptive-rank.conf'
old=home/'.local/opt/llama.cpp/7de1119-tg-k-scales'
new=home/'.local/opt/llama.cpp/7de1119-tg-adaptive-rank'
name='Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
first=root/'models'/name
source=home/'Download'/name
second=root/'models'/name.replace('00001-of','00002-of')
start,end=22180463712,22774349920
names=(backup/'entrypoints.txt').read_text().splitlines()
opener=build_opener(ProxyHandler({}))
def check(ok,reason):
    if not ok:raise RuntimeError(reason)
def request(path):
    with opener.open('http://127.0.0.1:8081/'+path,timeout=3) as f:return json.load(f)
def system(*args):
    return subprocess.check_output(['systemctl','--user',*args],text=True).strip()
def idle():
    catalog=request('v1/models')['data']
    check(len(catalog)==4 and all(row['status']['value']=='unloaded' for row in catalog),'Models busy. No switch.')
def check_files():
    for name1 in names:
        current=root/'bin'/name1
        check(current.is_symlink() and current.readlink() in (old/'bin'/name1,new/'bin'/name1),str(current))
    if drop.exists():
        check(not drop.is_symlink() and drop.read_bytes()==(data/drop.name).read_bytes(),'Unrecognized environment override')
def links(release):
    for x in names:
        tmp=root/'bin'/('.rank-switch-'+uuid.uuid4().hex)
        tmp.symlink_to(release/'bin'/x)
        os.replace(tmp,root/'bin'/x)
def config(enable):
    if enable:
        tmp=drop.with_name('.rank-'+uuid.uuid4().hex)
        with tmp.open('xb') as f:
            f.write((data/drop.name).read_bytes())
            os.fchmod(f.fileno(),0o644)
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,drop)
    elif drop.exists():
        check(drop.read_bytes()==(data/drop.name).read_bytes(),'Unexpected override during restore')
        drop.unlink()
def read_block(p,mode):
    with p.open('rb') as f:
        f.seek(start)
        b=f.read(end-start)
    check(len(b)==end-start,str(p))
    rows=[r.split() for r in (backup/'changed-tensors.txt').read_text().splitlines() if r.startswith('blk.40.')]
    pos=start
    for label,i,j,newhash,oldhash in rows:
        i,j=int(i),int(j)
        check(i==pos and j>i,label)
        check(hashlib.sha256(memoryview(b)[i-start:j-start]).hexdigest()==(newhash if mode=='new' else oldhash),str(p)+' '+label)
        pos=j
    check(pos==end and len(rows)==30,'incomplete tensor map')
    return b
def info(path):
    s=path.stat()
    return (s.st_size,int(s.st_mtime),s.st_ino,s.st_nlink)
def apply_block(fd,b):
    check(os.fstat(fd).st_ino==first.stat().st_ino==3407993 and os.fstat(fd).st_nlink==1,'file changed')
    v=memoryview(b)
    for i in range(0,len(b),4*1024*1024):
        chunk=v[i:i+4*1024*1024]
        check(os.pwrite(fd,chunk,start+i)==len(chunk),'short write')
    os.fsync(fd)
    for i in range(0,len(b),4*1024*1024):
        chunk=v[i:i+4*1024*1024]
        check(os.pread(fd,len(chunk),start+i)==chunk,'read-back mismatch')
ini=root/'model.ini'
def preset(release):
    return (backup/('model.ini.installed' if release==new else 'model.ini')).read_bytes()
def apply_preset(release):
    expected=preset(release)
    other=preset(old if release==new else new)
    check(len(other)==len(expected),'preset length changed')
    with ini.open('r+b',buffering=0) as f:
        fcntl.flock(f,fcntl.LOCK_NB|fcntl.LOCK_EX)
        current=f.read()
        if current==expected:return
        check(current==other,'unexpected config, refusing overwrite')
        changes=[i for i,(a,b) in enumerate(zip(other,expected)) if a!=b]
        start=min(changes)
        end=max(changes)+1
        try:
            check(os.pwrite(f.fileno(),expected[start:end],start)==end-start,'preset short write')
            os.fsync(f.fileno())
            check(ini.read_bytes()==expected,'preset mismatch')
        except BaseException:
            os.pwrite(f.fileno(),other[start:end],start)
            os.fsync(f.fileno())
            raise
def health(release):
    system('daemon-reload')
    system('start',unit)
    for _ in range(60):
        try:
            if request('health')['status']=='ok':break
        except Exception:time.sleep(0.25)
    else:raise RuntimeError('router failed health check')
    pid=system('show',unit,'-p','MainPID','--value')
    p=Path('/proc')/pid
    check((p/'exe').resolve()==release/'bin/llama-server','unexpected process binary')
    check((b'LLAMA_MOE_CACHE_ADAPTIVE=1' in (p/'environ').read_bytes().split(b'\0'))==(release==new),'unexpected policy setting')
    previous=json.loads((backup/'catalog.json').read_text())['data']
    if release==new:
        args=next(row['status']['args'] for row in previous if row['id']=='Qwen4-35B-A3B-text-think')
        check(args[args.index('--moe-cache-mib')+1]=='896','unexpected previous preset')
        args[args.index('--moe-cache-mib')+1]='832'
    check(ini.read_bytes()==preset(release),'incorrect preset')
    def catalog(rows):
        out={}
        for r in rows:
            args=r['status']['args'][1:].copy()
            args[args.index('--port')+1]='PORT'
            out[r['id']]=args
        return out
    check(catalog(request('v1/models')['data'])==catalog(previous),'model preset changed')
    for x in names:check((root/'bin'/x).resolve()==release/'bin'/x,x)
    print('Router healthy',pid,release,flush=True)
def change(rollback):
    subprocess.run(['sha256sum','--quiet','--check','SHA256SUMS'],cwd=backup,check=True)
    subprocess.run(['diff','-qr','--no-dereference',str(backup/old.name),str(old)],check=True)
    check_files()
    check(ini.read_bytes() in (preset(old),preset(new)),'model.ini modified since install')
    if rollback:
        check(info(first)[0]==23664328800,'unexpected model file size')
        snapshot=(backup/'models'/name)
        baseline=(backup/'original.sha256').read_text().splitlines()[0].split()[0]
        check(subprocess.check_output(['sha256sum',str(snapshot)],text=True).split()[0]==baseline,'old model hash mismatch')
        subprocess.run(['sha256sum','--quiet','--check','installed.sha256'],cwd=backup,check=True)
    before={s.split()[0]:tuple(map(int,s.split()[1:])) for s in (backup/'before.stat').read_text().splitlines()}
    check(info(second)==before[str(second)],'Second shard changed')
    check(info(first)[0]==23664328800 and info(first)[2:]==(3407993,1),'unexpected first shard')
    if not rollback:
        check(info(first)==before[str(first)] and info(source)==before[str(source)],'model changed after backup')
        check(not drop.exists(),'already configured')
        subprocess.run(['sha256sum','--quiet','--check',str(data/'release.sha256')],cwd=new,check=True)
        subprocess.run(['diff','-qr','--no-dereference',str(backup/'bin'),str(root/'bin')],check=True)
        subprocess.run(['diff','-qr','--no-dereference',str(backup/(unit+'.d')),str(cfg/(unit+'.d'))],check=True)
        for p in (root/'model.ini',cfg/unit):
            check(p.read_bytes()==(backup/p.name).read_bytes(),str(p))
    original=read_block(backup/'models'/name,'old')
    target=original if rollback else read_block(source,'new')
    if not rollback:check(read_block(first,'old')==original,'backup changed')
    active=system('show',unit,'-p','ActiveState','--value')=='active'
    if not rollback:check(active,'service no longer running')
    fd=os.open(first,os.O_RDWR|os.O_NOFOLLOW)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if active:idle()
        check(os.fstat(fd).st_ino==3407993,'first shard changed')
        print('Verified backup, all 30 tensors and idle status. Switching.',flush=True)
        system('stop',unit)
        dirty=False
        try:
            for p in Path('/proc').glob('[0-9]*/maps'):
                try:
                    if str(first) in p.read_text(errors='ignore'):raise RuntimeError('First shard still mapped '+str(p))
                except (FileNotFoundError,PermissionError,ProcessLookupError):pass
            dirty=True
            apply_block(fd,target)
            if rollback:os.utime(fd,ns=((backup/'models'/name).stat().st_atime_ns,(backup/'models'/name).stat().st_mtime_ns))
            release=old if rollback else new
            links(release)
            apply_preset(release)
            config(not rollback)
            health(release)
        except BaseException:
            if dirty:
                print('Switch failed, restoring previous release and weights.',flush=True)
                system('stop',unit)
                apply_block(fd,original)
                links(old)
                apply_preset(old)
                config(False)
                health(old)
            else:
                system('start',unit)
            raise
    finally:os.close(fd)
def abort(*args):raise InterruptedError('deployment interrupted')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['install','rollback'])
    arg=parser.parse_args()
    signal.signal(signal.SIGTERM,abort)
    with (home/'.local/state/llama.cpp/install.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        change(arg.action=='rollback')

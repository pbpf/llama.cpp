from pathlib import Path
import shutil,sys,subprocess,time,os,fcntl,tempfile,json,urllib.request as url
root=Path(__file__).resolve().parent
os.chdir(root)
inst=Path('/opt/llama')
bak=Path(Path('backup.path').read_text().strip())
conf=Path.home()/'.config/systemd/user/llama-vision.service.d/80-vram-poll1.conf'
service='llama-vision.service'
lock=(bak.parent/'install.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
client=url.build_opener(url.ProxyHandler({}))
def api(path):
    with client.open('http://127.0.0.1:8081/'+path,timeout=3) as resp: return json.load(resp)
def checkidle():
    assert all(m['status']['value']=='unloaded' for m in api('v1/models')['data']),'Production in use'
def run(*cmd,**kw):
    subprocess.run(list(map(str,cmd)),check=True,**kw)
def unit(task):
    run('systemctl','--user',task,service)
def start():
    run('systemctl','--user','daemon-reload')
    unit('start')
    for _ in range(70):
        try:
            if api('health')['status']=='ok' and 'Qwen4-35B-A3B-text-think' in [q['id'] for q in api('v1/models')['data']]:return
        except OSError:pass
        time.sleep(.25)
    raise RuntimeError('Service readiness failed')
def setini(src):
    data=src.read_bytes()
    with (inst/'model.ini').open('r+b') as f:
        f.write(data);f.truncate();f.flush();os.fsync(f.fileno())
def swap(source,keep):
    for s in ['lib','bin']:
        d=inst/s
        for p in sorted(d.iterdir()):
            if p==source[s] or p==keep[s]:continue
            p.rename(keep[s]/p.name)
            moved.append((keep[s]/p.name,p))
        for p in sorted(source[s].iterdir()):
            p.rename(d/p.name)
            moved.append((d/p.name,p))
    if rollback:
        conf.unlink()
        setini(bak/'model.ini')
    else:
        shutil.copy2('80-vram-poll1.conf',conf)
        setini(Path('model.ini.new'))
rollback=sys.argv[1:] == ['rollback']
assert sys.argv[1:] in ([],['rollback'])
run('sha256sum','--quiet','-c','SHA256SUMS',cwd=bak)
if rollback:
    run('bash','check-files.sh',str(inst),'current')
    assert conf.read_bytes()==Path(conf.name).read_bytes()
    assert (inst/'model.ini').read_bytes()==Path('model.ini.new').read_bytes()
else:
    run('bash','check-files.sh','staged','stage')
    assert not conf.exists()
    for s in ['bin','lib']:
        run('diff','--no-dereference','-qr',bak/s,inst/s)
    assert (inst/'model.ini').read_bytes()==(bak/'model.ini').read_bytes()
checkidle()
source={};keep={};moved=[]
current_ini=(inst/'model.ini').read_bytes()
try:
    for s in ('bin','lib'):
        source[s]=Path(tempfile.mkdtemp(dir=inst/s,prefix='.incoming-'))
        keep[s]=Path(tempfile.mkdtemp(dir=inst/s,prefix='.previous-'))
        run('cp','-a',str((bak if rollback else root/'staged')/s)+'/.',source[s])
    checkidle()
    unit('stop')
    try:
        swap(source,keep)
        if not rollback:run('bash','check-files.sh',inst,'installed')
        start()
    except BaseException:
        run('systemctl','--user','stop',service)
        for a,b in reversed(moved):a.rename(b)
        if rollback:shutil.copy2('80-vram-poll1.conf',conf)
        else:conf.unlink(missing_ok=True)
        (inst/'model.ini').write_bytes(current_ini)
        start()
        raise
    print('Healthy',service,'restored' if rollback else 'upgraded',flush=True)
finally:
    for d in [*source.values(),*keep.values()]:
        if d.is_dir() and (not any(d.iterdir()) or d in source.values() or len(moved)>0 and api('health')['status']=='ok'):
            shutil.rmtree(d)

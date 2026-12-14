from pathlib import Path
import os, shutil, json, time, subprocess, fcntl, hashlib, stat, concurrent.futures, datetime, sys
os.chdir(Path(__file__).resolve().parent)
os.umask(0o077)
def out(*args):print(datetime.datetime.now().isoformat(timespec='seconds'),*args,flush=True)
def lock(p):
    f=p.open('a')
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return f
home=Path.home();opt=Path('/opt/llama')
installation=lock(home/'.local/state/llama.cpp/install.lock')
bench=lock(Path('../tg-vram-study/bench.lock'))
data=Path('/media/__LOCAL_USER__/Data')
assert os.path.ismount(data) and (data/'backup').resolve()==data/'backup'
assert shutil.disk_usage(data).free>43*1024**3 and shutil.disk_usage(opt).free>38*1024**3
saved=data/'backup/llama.cpp'/('before-iq4-xs-'+time.strftime('%Y%m%d-%H%M%S'))
target=opt/'lib/llama.cpp/models'
assert not target.exists() and target.resolve()==target
assert not Path('backup.path').exists()
saved.mkdir(parents=True,mode=0o700)
(saved/'models').mkdir(mode=0o700)
Path('backup.path').write_text(str(saved)+'\n')
new=target.with_name('.incoming-iq4-xs-'+time.strftime('%H%M%S'))
new.mkdir(mode=0o700)
Path('incoming.path').write_text(str(new)+'\n')
conf=home/'.config/systemd/user'
svc='llama-vision.service'
for s in (opt/'model.ini',conf/svc):shutil.copy2(s,saved/s.name)
shutil.copytree(conf/(svc+'.d'),saved/(svc+'.d'))
for s in [saved/'model.ini',saved/svc,*sorted((saved/(svc+'.d')).glob('*'))]:
    assert s.is_file() and not s.is_symlink()
    with s.open('rb') as f:os.fsync(f.fileno())
with (saved/'service-before.txt').open('x') as f:
    subprocess.run(['systemctl','--user','show',svc,'-p','ActiveState','-p','MainPID','-p','NRestarts','-p','FragmentPath','-p','DropInPaths'],check=True,stdout=f)
subprocess.run(['bash','record.sh'],cwd='../iq4-xs-quality',stdout=Path('preflight.txt').open('x'),check=True)
assert Path('preflight.txt').read_bytes()==Path('../iq4-xs-quality/quality-101811.before').read_bytes()
out('Backup',saved,'Staging',new)
meta=json.loads(Path('../iq4-xs-quality/metadata.json').read_text())
def syncdir(d):
    fd=os.open(d,os.O_DIRECTORY|os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def identity(p):
    x=p.stat()
    return x.st_dev,x.st_ino,x.st_size,x.st_mtime_ns
def copy_pair(key,dest):
    results=[]
    for shard in meta[key]['shards']:
        src=Path(shard['path']); to=dest/src.name
        assert src.is_file() and src.resolve()==src and not to.exists()
        original=identity(src)
        assert original[2]==shard['bytes'] and original[0]!=dest.stat().st_dev
        out(key,'copy',src.name,original[2])
        h=hashlib.sha256(); st=time.monotonic(); prev=st
        with src.open('rb',buffering=0) as fi,to.open('xb') as fo:
            while block:=fi.read(4*1024**2):
                h.update(block); assert fo.write(block)==len(block)
                if time.monotonic()-prev>25:
                    prev=time.monotonic();out(key,src.name[-19:],round(100*fi.tell()/original[2],1),'%',round(fi.tell()/2**20/(prev-st),1),'MiB/s')
            fo.flush();os.fchmod(fo.fileno(),0o444);os.fsync(fo.fileno())
        assert identity(src)==original and to.stat().st_size==original[2]
        assert to.resolve()==to and to.stat().st_nlink==1
        hd=h.hexdigest()
        out(key,'copied, verifying',src.name,hd)
        with to.open('rb',buffering=0) as f:
            verify=hashlib.file_digest(f,'sha256').hexdigest()
        assert verify==hd,src.name
        results.append(dict(name=src.name,src=str(src),origin=original,bytes=original[2],sha256=hd,dest_ino=to.stat().st_ino))
        out(key,'verified',src.name)
    syncdir(dest)
    if key=='IQ4_XS':
        assert not target.exists()
        dest.chmod(0o755)
        dest.rename(target)
        syncdir(target.parent)
    Path(key+'.json').write_text(json.dumps(results,indent=2))
    return results
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    old=pool.submit(copy_pair,'Q4_K_M',saved/'models')
    iq=pool.submit(copy_pair,'IQ4_XS',new)
    qk=old.result();iq=iq.result()
for e in iq+qk:assert identity(Path(e['src']))==e['origin']
for src in (saved/'model.ini',saved/svc,*sorted((saved/(svc+'.d')).glob('*'))):
    assert src.read_bytes()==(opt/'model.ini' if src.name=='model.ini' else conf/src.relative_to(saved)).read_bytes()
shutil.copy2('preflight.txt',saved/'preflight.txt')
shutil.copy2('Q4_K_M.json',saved/'Q4_K_M.json')
with (saved/'SHA256SUMS').open('x') as f:
    for e in qk:print(e['sha256'],' models/'+e['name'],file=f)
    for p in sorted(saved.rglob('*')):
        if p.is_file() and p.parent!=saved/'models' and p.name!='SHA256SUMS':
            print(hashlib.sha256(p.read_bytes()).hexdigest(),' '+str(p.relative_to(saved)),file=f)
    f.flush();os.fsync(f.fileno())
syncdir(saved)
with Path('IQ4_XS.sha256').open('x') as f:
    for e in iq:print(e['sha256'],' '+str(target/e['name']),file=f)
shutil.copy2(saved/'SHA256SUMS',Path('backup.sha256'))
Path('ready').write_text(time.strftime('%F %T')+'\n')
out('SUCCESS, two independent verified copies per quantization including originals')

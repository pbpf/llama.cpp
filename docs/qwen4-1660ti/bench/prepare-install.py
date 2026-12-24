"""Assemble an independent physical install tree and a verified rollback copy."""
from pathlib import Path
import json,os,subprocess,shutil,time,hashlib,re,sys
import ab
D=ab.D
LIVE=Path('/opt/llama')
unit='llama-vision.service'
system=Path.home()/'.config/systemd/user'
OLD=ab.ALIAS
NEW='Qwen4-35B-A3B-think'
target=D/'install-tree'
src=D/'stage'
digest=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
def manifest(tree):
    return {str(p.relative_to(tree)):digest(p) for p in sorted(tree.rglob('*')) if p.is_file()}
assert (D/'system-before.txt').read_bytes()==(D/'system-after.txt').read_bytes()
assert subprocess.check_output(['bash',str(D/'bench/record.sh')])==(D/'system-before.txt').read_bytes()
assert not (D/'backup-location.txt').exists()
assert not (system/(unit+'.d/98-v120-fusion.conf')).exists()
target.mkdir(exist_ok=True)
# Build an all-regular-file tree. Version aliases are hard links within this tree.
canonical={}
for p in sorted(src.rglob('*')):
    if not p.is_file():continue
    rel=p.relative_to(src)
    if rel.parts[0]=='include':rel=Path('lib/llama.cpp')/rel
    assert rel.parts[0] in ('bin','lib') and 'models' not in rel.parts and p.resolve().is_relative_to(src)
    q=target/rel
    q.parent.mkdir(parents=True,exist_ok=True)
    if q.exists():q.unlink()
    if p.resolve() in canonical:
        os.link(canonical[p.resolve()],q)
    else:
        shutil.copy2(p,q)
        canonical[p.resolve()]=q
    if q.name.endswith('-config.cmake'):
        q.write_text(q.read_text().replace('${PACKAGE_PREFIX_DIR}/include','${PACKAGE_PREFIX_DIR}/lib/llama.cpp/include'))
    if q.name=='llama.pc':
        q.write_text(q.read_text().replace('/usr/local/include','/opt/llama/lib/llama.cpp/include').replace('/usr/local','/opt/llama'))
    if q.parent==target/'bin':q.chmod(0o755)
assert set(x.name for x in (LIVE/'bin').iterdir())==set(x.name for x in (target/'bin').iterdir())
for p in (D/'tested-fusion/bin').iterdir():
    q=target/('lib' if p.name.startswith('lib') else 'bin')/p.name
    assert not q.is_symlink() and digest(p)==digest(q), p
for p in (target/'bin').iterdir():
    info=subprocess.check_output(['ldd',str(p)],env=ab.clean_environment(),text=True,stderr=subprocess.STDOUT)
    assert not re.search('not found|/opt/(llama/lib|MATLAB)|build-fusion|build-stock',info),p
    for line in info.splitlines():
        if re.match(r'\s*lib(ggml|llama|mtmd)',line): assert str(target) in line,line
print('All programs resolve to staged libraries, server and libraries match tested bytes')
cfg=(LIVE/'model.ini').read_text()
assert cfg.count('['+OLD+']')==1 and '['+NEW+']' not in cfg
preset=(D/(NEW+'.ini.example')).read_text()
cfg=cfg.replace('沿用 text-think 名称和默认采样。','CPU 视觉投影，保留旧名称作为客户端别名。')
start=cfg.index('['+OLD+']')
end=cfg.index('\n\n',start)
proposed=preset[preset.index('['+NEW+']'):].strip()
for ln in cfg[start:end].splitlines()[1:]:
    if ln.strip():assert ln in proposed.splitlines(),ln
(target/'model.ini').write_text(cfg[:start]+proposed+cfg[end:])
(D/'98-v120-fusion.conf').write_text('[Service]\n'+(D/'fusion-env.conf.example').read_text().split('[Service]\n',1)[1])
base=Path.home()/'.local/state/llama-backups'/time.strftime('pre-v120-fusion-%Y%m%d-%H%M%S')
base.mkdir(mode=0o700,parents=True,exist_ok=False)
tree=base/'tree'; tree.mkdir()
paths=['bin','model.ini','lib/cmake','lib/pkgconfig','lib/llama.cpp/include']+[str(f.relative_to(LIVE)) for f in (LIVE/'lib').glob('*.so*')]
subprocess.run(['cp','-a','--parents',*paths,str(tree)],cwd=LIVE,check=True)
subprocess.run(['cp','-a',str(system/unit),str(system/(unit+'.d')),str(base)],check=True)
files=manifest(tree)
new=manifest(target)
for k,val in files.items():
    assert digest(LIVE/k)==val
    assert k in new or re.match(r'^lib/lib(ggml|llama|mtmd)[^/]*\.so\.1\.\d+\.\d+$',k),k
for k in new:
    assert not (LIVE/k).is_symlink()
    assert k in files or not (LIVE/k).exists()
    assert os.access((LIVE/k).parent if k!='model.ini' else LIVE/k,os.W_OK)
(base/'original.json').write_text(json.dumps(files,indent=2))
(base/'installed.json').write_text(json.dumps(new,indent=2))
(D/'backup-location.txt').write_text(str(base)+'\n')
print('Backup',base,'verified',len(files),'staged',len(new),'files')

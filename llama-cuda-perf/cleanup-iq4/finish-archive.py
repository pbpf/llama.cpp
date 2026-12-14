from archive import *
import time
assert Path('remote.ok').read_text().strip()==digest(Path('archive.json'))
meta=json.load(open('archive.json'))
v=Path('verify2.git').resolve()
base=root/'llama-111'
assert {Path(l.split(' ',1)[1]) for l in git(base,'worktree','list','--porcelain').splitlines() if l.startswith('worktree ')}=={root/k for k in info}
assert set(git(base,'rev-list','--all').splitlines())==set(info.values())
for k,r in meta.items():
    d=root/k
    assert inspect(k)==r['files']
    assert git(v,'rev-parse',r['ref'])==r['sha']
    assert git(v,'rev-parse',r['ref']+'^{tree}')==r['tree']
    assert git(d,'ls-files','-v').splitlines() and all(l.startswith('H ') for l in git(d,'ls-files','-v').splitlines())
    for f in d.glob('build*'):
        if not f.is_dir():continue
        assert not f.is_symlink() and f.name in ('build','build-mmq','build-cuda','build-lto')
        assert not any(p.suffix in ('.gguf','.safetensors','.tar') or p.name=='.git' for p in f.rglob('*'))
    assert d.resolve()==d and d.parent==root
    print('verified',d)
for proc in Path('/proc').glob('[0-9]*'):
    try:
        if proc.stat().st_uid!=os.getuid():continue
        lines=[os.readlink(proc/'cwd'),os.readlink(proc/'exe'),(proc/'maps').read_text()]
        assert not any(str(root/k)+'/' in s or str(root/k)==s for s in lines for k in info),proc
    except OSError:pass
refs=git(base,'ls-remote',url,*[q['ref'] for q in meta.values()])
assert {tuple(l.split()) for l in refs.splitlines()}=={(q['sha'],q['ref']) for q in meta.values()}
sizes=int(sp.check_output(['du','-B1','--total','-s',*[str(root/k)for k in info]],text=True).splitlines()[-1].split()[0])
for k in info:assert inspect(k)==meta[k]['files']
git(base,'worktree','remove','--force',str(root/'llama-110'))
assert not (root/'llama-110').exists() and inspect('llama-111')==meta['llama-111']['files']
shutil.rmtree(base)
assert not any((root/k).exists() for k in info)
for k in info:Path(k+'.index').unlink(missing_ok=True)
shutil.rmtree(v)
print('deleted after remote verification, released bytes',sizes)

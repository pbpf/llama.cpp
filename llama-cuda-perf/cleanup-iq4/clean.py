from audit import *
a=root/'deploy-vram-poll1'
targets=[up/'build-sm75',a/'staged',a/'stage-before-check',a/'repo-build',root/'tg-vram-stream',up/'local-results/deploy/release']
assert (root/'cleanup-iq4/audit.log').read_text().endswith('backup blob matched\n')
assert not g(up,'status','--porcelain','--untracked-files=no') and g(up,'rev-parse','HEAD')==old
assert set(g(up,'ls-files','--others','--directory').splitlines()) <= {'build-sm75/','gguf-py/gguf/__pycache__/','local-results/'}
assert g(fork,'rev-parse','HEAD')==head and not g(fork,'status','--porcelain')
assert (up/'local-results/backup-b1b770d/llama-b1b770d.tar').stat().st_size==703887360
for d in targets:
    assert d.is_dir() and d.resolve()==d and d.is_relative_to(root.parent)
    assert not any(x.name.endswith(('.gguf','.safetensors','.tar','.nsys-rep')) or x.name in ('.git','model.ini') for x in d.rglob('*'))
    if d.name in ('staged','stage-before-check','tg-vram-stream','release'):
        assert set(p.name for p in d.iterdir())<=set(['bin','lib','include'])
    else:assert 'CMAKE_HOME_DIRECTORY:INTERNAL='+str(up if d.name=='build-sm75' else fork)+'\n' in (d/'CMakeCache.txt').read_text()
    print('old build',size(d),d,flush=True)
for proc in Path('/proc').glob('[0-9]*'):
    try:
        if proc.stat().st_uid!=os.getuid():continue
        lines=[os.readlink(proc/'cwd'),os.readlink(proc/'exe'),(proc/'maps').read_text()]
        assert not any(str(d)+'/' in s or str(d)==s for s in lines for d in targets)
    except OSError:pass
before=size(up)+sum(size(p) for p in targets if not p.is_relative_to(up))
# Unpopulate tracked files only. Preserve the local git origin used by source and all local results.
g(up,'sparse-checkout','set','--no-cone','!/*')
assert not g(up,'status','--porcelain','--untracked-files=no')
print('tracked materialized after cleanup',sum(not x.startswith('S ') for x in g(up,'ls-files','-t').splitlines()),flush=True)
for d in targets:shutil.rmtree(d)
print('released bytes',before-size(up),flush=True)
print('preserved old Git remote and backup',g(up,'rev-parse','HEAD'),(up/'local-results/backup-b1b770d/llama-b1b770d.tar').stat().st_size)

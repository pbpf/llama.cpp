from service import *
from stage import digest
lib=opt/'lib'
files=['libllama.so.1.1.1','libggml-cpu.so.1.2.0']
def aliases(n):
    return [n,n.split('.so')[0]+'.so.1',n.split('.so')[0]+'.so']
def saved(f,variant):return (previous/'lib' if variant=='old' else here/'new')/f
def checkdisk(which):
    for n in files:
        allpaths=[lib/k for k in aliases(n)]
        assert all(samefile(p,saved(n,which)) for p in allpaths)
        assert len({p.stat().st_ino for p in allpaths})==1
    assert samefile(binary,previous/'bin/llama-server')
    assert read('weights.json')==[[str(w),w.stat().st_ino,w.stat().st_size,w.stat().st_mtime_ns] for w in weights(which)]
    config_ok(which)
def change(which):
    check(property_value('ActiveState') in ('inactive','failed'),'router must be stopped')
    with tempfile.TemporaryDirectory(dir=lib,prefix='.stage-guard-') as d:
        for n in files:
            t=Path(d)/n
            shutil.copy2(saved(n,which),t)
            with t.open('rb') as f:os.fsync(f.fileno())
            for k in aliases(n)[1:]:os.link(t,Path(d)/k)
        for n in files:
            for k in aliases(n):os.replace(Path(d)/k,lib/k)
    fsync_dir(lib)
    write_conf(which)
    checkdisk(which)
def runinstall(mode):
    if mode not in ('apply','rollback','verify','check'):raise ValueError(mode)
    old,new=('new','old') if mode=='rollback' else ('old','new')
    lock=acquire(Path.home()/'.local/state/llama.cpp/install.lock')
    bench=acquire(here.parent/'tg-vram-study/bench.lock')
    for f in ['backup.sha256','new.sha256']:run('sha256sum','--quiet','-c',f)
    if mode=='verify':
        checkdisk('new');verify('new');return
    checkdisk(old)
    assert presets(8081)==read('presets.'+old+'.json')
    if mode=='check':return
    wait_idle()
    log('Confirmed idle',states())
    system('stop',service)
    try:
        change(new)
        start(new)
        verify(new)
    except BaseException:
        log('Restoring prior installation')
        system('stop',service)
        change(old)
        start(old)
        verify(old,False)
        raise
    log('Installed',new,property_value('MainPID'))
if __name__=='__main__':runinstall(sys.argv[1])

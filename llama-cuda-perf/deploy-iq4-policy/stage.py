from service import *
import hashlib
def digest(path):
    return hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
def save():
    assert not drop.exists()
    candidate=here.parent/'iq4-policy/guard'
    assert not previous.exists()
    previous.mkdir(mode=0o700)
    shutil.copy2(ini,previous/'model.ini')
    shutil.copy2(base/service,previous/service)
    shutil.copytree(dropdir,previous/dropdir.name)
    shutil.copytree(opt/'bin',previous/'bin')
    (previous/'lib').mkdir()
    for file in (opt/'lib').glob('*.so*'):
        assert not file.is_symlink()
        if file.is_file():shutil.copy2(file,previous/'lib'/file.name)
    Path('backup.sha256').write_text(''.join(digest(p)+'  '+str(p.relative_to(here))+'\n' for p in sorted(previous.rglob('*')) if p.is_file()))
    assert len(weights('old'))==2
    Path('weights.json').write_text(json.dumps([[str(w),w.stat().st_ino,w.stat().st_size,w.stat().st_mtime_ns] for w in weights('old')]))
    orig=ini.read_text(); front,tail=orig.split('['+alias+']')
    assert 'threads = 8\n' in tail and 'moe-cache-mib = 896' in tail and 'reasoning = on' in tail
    data=front.replace('Q8_0 KV、896 MiB 专家缓存、32 MiB 预取','Q8_0 KV、1280 MiB 专家缓存、32 MiB 预取')+'['+alias+']'+tail.replace('threads = 8\n','threads = 6\n').replace('moe-cache-mib = 896','moe-cache-mib = 1280')
    Path('model.ini.new').write_text(data)
    db=presets(8081)
    Path('presets.old.json').write_text(json.dumps(db,indent=2,ensure_ascii=False))
    db[alias].update({'threads':'6','moe-cache-mib':'1280'})
    Path('presets.new.json').write_text(json.dumps(db,indent=2,ensure_ascii=False))
    need=['libllama.so.1.1.1','libggml-cpu.so.1.2.0']
    (here/'new').mkdir()
    for name in need:
        src=candidate/'lib'/name
        assert not src.is_symlink()
        shutil.copy2(src,here/'new'/name)
    Path('new.sha256').write_text(''.join(digest(p)+'  '+str(p.relative_to(here))+'\n' for p in sorted((here/'new').glob('*'))))
    config_ok('old')
    print('backup ready',states())
if __name__=='__main__':save()

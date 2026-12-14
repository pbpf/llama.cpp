from pathlib import Path
import shutil,os,json,subprocess,hashlib,sys
base=Path(__file__).resolve().parent
pkg=base.parent/'tg-vram-stream'
inst=Path('/opt/llama')
dest=base/'staged'
backup=Path((base/'backup.path').read_text().strip())
assert not dest.exists()
shutil.copytree(pkg,dest,symlinks=False)
shutil.copytree(base/'examples-build/bin',dest/'bin',dirs_exist_ok=True)
assert set(p.name for p in (dest/'bin').iterdir())==set(p.name for p in (inst/'bin').iterdir())|{'test-backend-ops'}
for p in (pkg/'lib').iterdir():
    if p.is_symlink():
        assert p.resolve().parent==pkg/'lib'
        entry=dest/'lib'/p.name
        entry.unlink()
        entry.hardlink_to(dest/'lib'/p.resolve().name)
h=dest/'lib/llama.cpp/include'
shutil.copytree(Path.home()/'.local/opt/llama.cpp/7de1119/include',h)
tree=base.parent/'llama.cpp-qwen4-1660ti'
for p in h.iterdir():
    assert any((tree/k/p.name).is_file() and (tree/k/p.name).read_bytes()==p.read_bytes() for k in ['ggml/include','include','tools/mtmd','tools/mtmd/debug']),p
for p in (dest/'lib/cmake').glob('*/*-config.cmake'):
    t=p.read_text(); assert '${PACKAGE_PREFIX_DIR}/include' in t
    p.write_text(t.replace('${PACKAGE_PREFIX_DIR}/include','${PACKAGE_PREFIX_DIR}/lib/llama.cpp/include'))
pc=dest/'lib/pkgconfig/llama.pc'
pc.write_text(pc.read_text().replace(str(Path.home()/'.local/opt/llama.cpp/7de1119'),str(inst)).replace('/opt/llama/include','/opt/llama/lib/llama.cpp/include'))
assert not any(p.is_symlink() for p in dest.rglob('*'))
ini=(backup/'model.ini').read_text()
assert ini.count('moe-cache-mib = 832')==1
ini=ini.replace('832 MiB GPU 专家缓存','896 MiB GPU 专家缓存，32 MiB 预取，poll 1').replace('moe-cache-mib = 832','moe-cache-mib = 896\nthreads-batch = 8\npoll = 1\npoll-batch = 1')
(base/'model.ini.new').write_text(ini)
(base/'80-vram-poll1.conf').write_text('[Service]\nEnvironment=GGML_COMPACT_INDEXER=1\nEnvironment=LLAMA_MOE_PREFETCH_MIB=32\n')
with (base/'release.sha256').open('w') as out:
    for p in sorted(dest.rglob('*')):
        if p.is_file():
            print(hashlib.sha256(p.read_bytes()).hexdigest(),' '+str(p.relative_to(dest)),file=out)
print('Ready',len(list((dest/'bin').iterdir())),'commands')

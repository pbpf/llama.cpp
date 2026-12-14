from pathlib import Path
import difflib,hashlib,os,subprocess,shlex,shutil,sys
here=Path(__file__).resolve().parent
lab=here.parent
src=lab.parent/'llama-upstream-20261210'
b=src/'build-sm75'
env=dict(PATH='/usr/local/cuda-13.0/bin:/usr/bin:/bin',LANG='C.UTF-8',HOME='/home/benchmark')
base=lab/'tg-adaptive-rank'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def cmd(t):
    s=subprocess.check_output(['ninja','-t','commands',t],env=env,cwd=b,text=True).strip().splitlines()[-1]
    assert '/opt/llama/lib' not in s and '/opt/MATLAB' not in s
    return shlex.split(s)
def run(c):subprocess.run(c,cwd=b,env=env,check=True)
def build(name,code):
    assert name.isalnum()
    work=here/'obj'/name
    work.mkdir(parents=True,exist_ok=True)
    dest=lab/('tg-vram-'+name)
    obj='ggml/src/CMakeFiles/ggml-base.dir/ggml-alloc.c.o'
    t='bin/libggml-base.so.1.2.0'
    target=Path(t).name
    assert digest(b/t)==digest(base/'lib'/target)
    c=cmd(obj)
    path=c[c.index('-c')+1]
    (work/'ggml-alloc.c').write_text(code)
    c[c.index('-o')+1]=str(work/'alloc.o')
    c[c.index('-MF')+1]=str(work/'alloc.d')
    c[c.index('-c')+1]=str(work/'ggml-alloc.c')
    c[1:1]=['-I'+str(src/'ggml/src'),f'-ffile-prefix-map={work}/ggml-alloc.c={path}']
    run(c)
    if not dest.exists():shutil.copytree(base,dest,symlinks=True)
    c=cmd(t)[2:-2]
    c[c.index(obj)]=str(work/'alloc.o')
    c[c.index(t)]=str(work/target)
    c=[v.replace(r'\$','$') if not v.startswith('-Wl,--dependency-file=') else '-Wl,--dependency-file='+str(work/'link.d') for v in c]
    run(c)
    if name=='control':assert digest(work/target)==digest(base/'lib'/target)
    os.replace(work/target,dest/'lib'/target)
    libs=subprocess.check_output(['ldd',str(dest/'bin/llama-server')],env=env,text=True)
    assert all(p not in libs for p in ['not found','/opt/MATLAB/','/opt/llama/lib/'])
    (work/'ldd.txt').write_text(libs)
    for f in (dest/'lib').glob('*.so'):
        if f.resolve().name!=target:assert digest(f)==digest(base/'lib'/f.name)
    print(dest,digest(dest/'lib'/target))
    (work/'change.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),code.splitlines(True),'a/ggml/src/ggml-alloc.c','b/ggml/src/ggml-alloc.c')))
original=(src/'ggml/src/ggml-alloc.c').read_text()
assert original==(lab/'source/ggml/src/ggml-alloc.c').read_text()
if __name__=='__main__':
    name=sys.argv[1]
    code=original
    if name!='control':
        for target,inc in [('    // allocate tensors\n','compact.inc'),('        // allocate node\n','mask.inc')]:
            assert code.count(target)==1,target
            code=code.replace(target,(here/inc).read_text()+target)
    build(name,code)

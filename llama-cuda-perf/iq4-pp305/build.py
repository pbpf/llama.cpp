from pathlib import Path
import os,shlex,subprocess,hashlib,shutil,sys,difflib
here=Path(__file__).resolve().parent
lab=here.parent;os.chdir(here)
src=lab/'llama.cpp-qwen4-1660ti'
rank=lab/'tg-rank-study';ref=rank/'reference/src'
base=here/'guard';root=lab/'build'
env=dict(PATH='/usr/local/cuda-13.0/bin:/usr/bin:/bin',LANG='C.UTF-8',HOME='/home/benchmark')
original=lab/'tg-vram-study/obj/stream'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def cmd(t):
    s=subprocess.check_output(['ninja','-t','commands',t],env=env,cwd=root,text=True).strip().splitlines()[-1]
    assert '/opt/llama/lib' not in s and '/opt/MATLAB' not in s
    return shlex.split(s)
def build(name,mod,extra_objects=None):
    assert name.isalnum() and name!='base'
    work=here/'obj'/name;work.mkdir(parents=True,exist_ok=True)
    out=here/name
    entries=['llama-context.cpp','llama-moe-cache.cpp','llama-moe-cache.h']
    patch=''
    for p in original.glob('*.h'):shutil.copy2(p,work/p.name)
    changes=dict(extra_objects or {})
    for f in entries:
        p=src/'src'/f
        assert p.read_bytes()==(original/f).read_bytes()
        content=mod.get(f,p.read_text())
        (work/f).write_text(content)
        patch+=''.join(difflib.unified_diff(p.read_text().splitlines(True),content.splitlines(True),'a/src/'+f,'b/src/'+f))
    (work/'policy.patch').write_text(patch)
    for f in entries[:2]:
        key=f'src/CMakeFiles/llama.dir/{f}.o'
        if f not in mod and name!='sham' and entries[-1] not in mod:
            changes[key]=str(original/(f+'.o'));continue
        c=cmd(key);old=c[c.index('-c')+1];file=work/f
        c[c.index('-c')+1]=str(file);c[c.index('-o')+1]=str(work/(f+'.o'));c[c.index('-MF')+1]=str(work/(f+'.d'))
        c[1:1]=['-I'+str(work),'-I'+str(ref),'-I'+str(ref.parent/'ggml/include'),f'-ffile-prefix-map={file}={old}',f'-ffile-prefix-map={work}/={lab}/source/src/',f'-ffile-prefix-map={ref}/={lab}/source/src/',f'-ffile-prefix-map={ref.parent}/ggml/include/={lab}/source/ggml/src/../include/']
        subprocess.run(c,cwd=root,env=env,check=True)
        changes[key]=str(work/(f+'.o'))
    changes['src/CMakeFiles/llama.dir/llama-graph.cpp.o']=str(rank/'obj/llama-graph.cpp.o')
    lib='libllama.so.1.1.1';target='bin/'+lib;changes[target]=str(work/lib)
    c=cmd(target)[2:-2]
    for i,v in enumerate(c):
        if v.startswith('-Wl,--dependency-file='):c[i]=f'-Wl,--dependency-file={work}/link.d'
        elif v.startswith('-Wl,-rpath,'):c[i]=v.replace(r'\$','$')
        elif v.startswith('bin/libggml'):c[i]=str(base/'lib'/Path(v).name)
        elif v in changes:c[i]=changes[v]
    subprocess.run(c,cwd=root,env=env,check=True)
    if name=='sham':assert sha(work/lib)==sha(base/'lib'/lib)
    if not out.exists():shutil.copytree(base,out,symlinks=True)
    os.replace(work/lib,out/'lib'/lib)
    ld=subprocess.check_output(['ldd',str(out/'bin/llama-server')],env=env,text=True)
    assert all(p not in ld for p in ['not found','/opt/MATLAB/','/opt/llama/lib/'])
    (work/'ldd.txt').write_text(ld)
    print(name,sha(out/'lib'/lib),'patch',len(patch),flush=True)
if __name__=='__main__':build('sham',{})

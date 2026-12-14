"""Build a private overlay against the same llama.cpp object set as tg-k-scales."""
from pathlib import Path
import subprocess, shlex, shutil, os, sys, hashlib, difflib
here=Path(__file__).resolve().parent
lab=here.parent
base=lab/'tg-k-scales'
prod=Path('/opt/llama/bin/llama-server').resolve().parents[1]
root=lab/'build'
src=here/'reference/src'
name=sys.argv[1]
assert (name=='tg-adaptive' or name.startswith('tg-adaptive-')) and name.replace('-','').isalnum()
out=lab/name
work=here/'obj'/name
work.mkdir(exist_ok=True,parents=True)
env={'HOME':'/home/benchmark','LANG':'C.UTF-8','PATH':'/usr/local/cuda-13.0/bin:/usr/bin:/bin'}
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def args(target):
    line=subprocess.check_output(['ninja','-t','commands',target],cwd=root,text=True,env=env).strip().splitlines()[-1]
    assert '/opt/MATLAB/' not in line and '/opt/llama/lib' not in line
    return shlex.split(line)
def run(cmd):
    subprocess.run(cmd,env=env,cwd=root,check=True)
target='bin/libllama.so.1.1.1'
lib=Path(target).name
for f in [Path('bin/llama-server'),Path('lib')/lib,Path('lib/libggml-cpu.so.1'),Path('lib/libggml-cuda.so.1'),Path('lib/libggml-base.so.1')]:
    assert digest(prod/f)==digest(base/f),f
a=src/'llama-moe-cache.cpp'
code=a.read_text()
if len(sys.argv)>2:
    code=Path(sys.argv[2]).read_text()
    assert code!=a.read_text()
    (work/'policy.patch').write_text(''.join(difflib.unified_diff(a.read_text().splitlines(True),code.splitlines(True),'a/src/llama-moe-cache.cpp','b/src/llama-moe-cache.cpp')))
(work/a.name).write_text(code)
replace={}
for unit in ['llama-context.cpp','llama-graph.cpp','llama-moe-cache.cpp']:
    obj=f'src/CMakeFiles/llama.dir/{unit}.o'
    cmd=args(obj)
    original=cmd[cmd.index('-c')+1]
    file=work/unit if unit==a.name else src/unit
    result=(work if unit==a.name else here/'obj')/(unit+'.o')
    if unit==a.name or not result.exists():
        cmd[cmd.index('-c')+1]=str(file)
        cmd[cmd.index('-o')+1]=str(result)
        cmd[cmd.index('-MF')+1]=str(result)+'.d'
        cmd[1:1]=['-I'+str(src),'-I'+str(src.parent/'ggml/include'),f'-ffile-prefix-map={file}={original}',f'-ffile-prefix-map={src}/={lab}/source/src/',f'-ffile-prefix-map={src.parent}/ggml/include/={lab}/source/ggml/src/../include/']
        run(cmd)
    replace[obj]=str(result)
if not out.exists():
    shutil.copytree(base,out,symlinks=True)
dest=out/'lib'/lib
assert dest.is_file() and not dest.is_symlink()
stage=work/lib
cmd=args(target)
assert cmd[:2]==[':', '&&'] and cmd[-2:]==['&&',':']
cmd=cmd[2:-2]
replace[target]=str(stage)
for i,x in enumerate(cmd):
    if x.startswith('-Wl,--dependency-file='):
        cmd[i]=f'-Wl,--dependency-file={work}/link.d'
    elif x.startswith('-Wl,-rpath,'):
        cmd[i]=x.replace(r'\$','$')
    elif x.startswith('bin/libggml'):
        cmd[i]=str(base/'lib'/Path(x).name)
    elif x in replace:
        cmd[i]=replace[x]
run(cmd)
os.replace(stage,dest)
libs=subprocess.check_output(['ldd',str(out/'bin/llama-server')],env=env,text=True)
assert all(p not in libs for p in ['not found','/opt/MATLAB/','/opt/llama/lib/'])
(work/'ldd.txt').write_text(libs)
print(dest,digest(dest),'production',digest(base/'lib'/lib))

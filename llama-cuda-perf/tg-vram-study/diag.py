from pathlib import Path
import subprocess,shlex,shutil
here=Path.cwd()
lab=here.parent
src=lab/'source/ggml/src'
b=lab/'build'
dest=lab/'tg-vram-diag'
env=dict(PATH='/usr/local/cuda-13.0/bin:/usr/bin:/bin',LANG='C.UTF-8',HOME='/home/benchmark')
def cmd(t):
    s=subprocess.check_output(['ninja','-t','commands',t],env=env,cwd=b,text=True).strip().splitlines()[-1]
    assert '/opt/llama/lib' not in s and '/opt/MATLAB' not in s
    return shlex.split(s)
a=(src/'ggml-alloc.c').read_text()
x='    chunk->max_size = MAX(chunk->max_size, addr.offset + size);'
assert a.count(x)==1
a=a.replace(x,r'''    if (addr.offset+size > chunk->max_size && (size>=4*1024*1024 || addr.offset+size>390*1024*1024)) {
        fprintf(stderr,"GROW %p %9.2f %9.2f %9.2f %-22s %s %s %ld %ld %ld %ld\n", (void *)alloc, (addr.offset+size)/1048576., addr.offset/1048576., size/1048576., tensor->name, ggml_op_name(tensor->op), ggml_type_name(tensor->type), tensor->ne[0],tensor->ne[1],tensor->ne[2],tensor->ne[3]);
    }
'''+x)
a=a.replace(x,Path('trace.inc').read_text()+x)
x='static void ggml_dyn_tallocr_free_bytes(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, size_t size) {'
a=a.replace(x,x+r"""
    if (getenv("LLAMA_VRAM_DIAG")) {
        fprintf(stderr,"EV %p F %zu %zu\n", (void *)alloc, addr.offset, aligned_offset(NULL, size, alloc->alignment));
    }""")
x='static void ggml_dyn_tallocr_reset(struct ggml_dyn_tallocr * alloc) {'
a=a.replace(x,x+r"""
    if (getenv("LLAMA_VRAM_DIAG")) {
        fprintf(stderr,"EV %p R 0 0\n", (void *)alloc);
    }""")
(here/'ggml-alloc.c').write_text(a)
obj='ggml/src/CMakeFiles/ggml-base.dir/ggml-alloc.c.o'
t='bin/libggml-base.so.1.2.0'
c=cmd(obj)
c[c.index('-o')+1]=str(here/'diag.o')
c[c.index('-MF')+1]=str(here/'diag.d')
c[c.index('-c')+1]=str(here/'ggml-alloc.c')
subprocess.run(c,cwd=b,env=env,check=True)
if not dest.exists():shutil.copytree(lab/'tg-adaptive-rank',dest,symlinks=True)
c=cmd(t)[2:-2]
c[c.index(obj)]=str(here/'diag.o')
c[c.index(t)]=str(dest/'lib'/Path(t).name)
c=[v.replace(r'\$','$') if not v.startswith('-Wl,--dependency-file=') else '-Wl,--dependency-file='+str(here/'diag.link.d') for v in c]
subprocess.run(c,cwd=b,env=env,check=True)

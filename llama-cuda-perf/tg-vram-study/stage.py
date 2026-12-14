from build import *
from concurrent.futures import ThreadPoolExecutor
rank=lab/'tg-rank-study'
ref=rank/'reference/src'
parent=lab/'tg-vram-narrow'
name=sys.argv[1]
assert name.isalnum() and name not in ('narrow','control','pack')
out=lab/('tg-vram-'+name)
work=here/'obj'/name
work.mkdir(parents=True,exist_ok=True)
files=['llama-context.cpp','llama-moe-cache.cpp','llama-moe-cache.h']
before={f:((rank if f=='llama-moe-cache.cpp' else ref)/f).read_text() for f in files}
orig=before.copy()
def subst(f,x,y):
    assert orig[f].count(x)==1,x
    orig[f]=orig[f].replace(x,y)
def inc(s):return (here/(s+'.inc')).read_text()
if name!='sham':
    f=files[1]
    subst(f,'    moe_cache_pins pins;','    moe_cache_pins pins;\n'+inc('stage'))
    mark='    }\n\n    // the device that caches layer il'
    subst(f,mark,inc('stage-init')+mark)
    subst(f,'    ~impl() {','''    ~impl() {
        if (stage_stream) {
            ggml_backend_synchronize(stage_stream.get());
            LLAMA_LOG_INFO("%s: prefetched %.2f MiB of expert weights\\n", __func__, staged_bytes/1048576.0);
        }''')
    mark='int64_t llama_moe_cache::copy_experts('
    subst(f,mark,inc('stage-api')+mark)
    subst(f,'    if (pimpl->buf_host) {','''    if (pimpl->stage_buffer) {
        auto * buf = pimpl->stage_buffer.get();
        res[ggml_backend_buffer_get_type(buf)] += ggml_backend_buffer_get_size(buf);
    }
    if (pimpl->buf_host) {''')
    f=files[2]
    mark='    // for large batches: copy the experts'
    subst(f,mark,'''    int64_t take_prefix(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst);
    void prefetch_next(ggml_backend_t backend, const ggml_tensor * w);

'''+mark)
    f=files[0]
    subst(f,'    for (int64_t first = 0; first < n_expert; ) {','''    const bool prefetch = lctx->moe_cache && ids->ne[1] >= 256;
    int64_t prefix = prefetch ? lctx->moe_cache->take_prefix(backend, src, dst) : 0;
    // Keep the MMQ padding copy when the staged prefix ends a run of selected experts.
    if (prefix > 0 && prefix < n_expert && st.used[prefix - 1] && !st.used[prefix]) {
        --prefix;
    }
    for (int64_t first = prefix; first < n_expert; ) {''')
    mark='        lctx->moe_cache->flush_uploads(backend);'
    subst(f,mark,mark+'''
        if (prefetch) {
            lctx->moe_cache->prefetch_next(backend, src);
        }''')
for file in ref.glob('*.h'):
    if file.name not in files:shutil.copy2(file,work/file.name)
patch=''
for f in files:
    (work/f).write_text(orig[f])
    patch+=''.join(difflib.unified_diff(before[f].splitlines(True),orig[f].splitlines(True),'a/src/'+f,'b/src/'+f))
(work/'change.patch').write_text(patch)
root=lab/'build'
def get_cmd(t):
    s=subprocess.check_output(['ninja','-t','commands',t],env=env,cwd=root,text=True).strip().splitlines()[-1]
    assert '/opt/llama/lib' not in s and '/opt/MATLAB' not in s
    return shlex.split(s)
def compile_unit(f):
    key=f'src/CMakeFiles/llama.dir/{f}.o'
    c=get_cmd(key)
    file=work/f
    old=c[c.index('-c')+1]
    c[c.index('-c')+1]=str(file)
    c[c.index('-o')+1]=str(work/(f+'.o'))
    c[c.index('-MF')+1]=str(work/(f+'.d'))
    c[1:1]=['-I'+str(work),'-I'+str(ref),'-I'+str(ref.parent/'ggml/include'),f'-ffile-prefix-map={file}={old}',f'-ffile-prefix-map={work}/={lab}/source/src/',f'-ffile-prefix-map={ref}/={lab}/source/src/',f'-ffile-prefix-map={ref.parent}/ggml/include/={lab}/source/ggml/src/../include/']
    subprocess.run(c,cwd=root,env=env,check=True)
    return key,str(work/(f+'.o'))
with ThreadPoolExecutor(2) as pool: changed=dict(pool.map(compile_unit,files[:2]))
changed['src/CMakeFiles/llama.dir/llama-graph.cpp.o']=str(rank/'obj/llama-graph.cpp.o')
lib='libllama.so.1.1.1'
target='bin/'+lib
changed[target]=str(work/lib)
c=get_cmd(target)[2:-2]
for i,v in enumerate(c):
    if v.startswith('-Wl,--dependency-file='): c[i]=f'-Wl,--dependency-file={work}/link.d'
    elif v.startswith('-Wl,-rpath,'):c[i]=v.replace(r'\$','$')
    elif v.startswith('bin/libggml'):c[i]=str(parent/'lib'/Path(v).name)
    elif v in changed:c[i]=changed[v]
subprocess.run(c,cwd=root,env=env,check=True)
if name=='sham':assert digest(work/lib)==digest(parent/'lib'/lib)
if not out.exists():shutil.copytree(parent,out,symlinks=True)
os.replace(work/lib,out/'lib'/lib)
ld=subprocess.check_output(['ldd',str(out/'bin/llama-server')],env=env,text=True)
assert all(p not in ld for p in ['not found','/opt/MATLAB/','/opt/llama/lib/'])
(work/'ldd.txt').write_text(ld)
print(out,digest(out/'lib'/lib))

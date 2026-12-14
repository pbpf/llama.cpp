from build import *
from window import change
unit='ggml/src/ggml-cuda/ggml-cuda.cu'
target='bin/libggml-cuda.so.1.2.0'
obj='ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/ggml-cuda.cu.o'
original=(src/unit).read_text()
assert original==(lab/'source'/unit).read_text()
assert sha(root/target)==sha(base/'lib'/Path(target).name)
def release(s):
    s=change(s,'static void ggml_backend_cuda_free(ggml_backend_t backend) {','''// The scheduler synchronizes the stream before reusing the expert input.
 // Keep this optional wait per backend. Do not change global device flags
 // or how single-token decode waits for the GPU.
struct ggml_cuda_expert_backend final : ggml_backend_cuda_context {
    using ggml_backend_cuda_context::ggml_backend_cuda_context;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const bool event_wait = ggml_cuda_env_flag("GGML_CUDA_MOE_EVENT_WAIT");
    bool large_expert = false;
    cudaEvent_t ready = nullptr;

    ~ggml_cuda_expert_backend() {
        if (ready != nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaEventDestroy(ready));
        }
    }
#endif
};

static void ggml_backend_cuda_free(ggml_backend_t backend) {'''.replace('\n //','\n//'))
    s=change(s,'    delete cuda_ctx;','    delete static_cast<ggml_cuda_expert_backend *>(cuda_ctx);')
    s=change(s,'new ggml_backend_cuda_context(device);','new ggml_cuda_expert_backend(device);')
    s=change(s,'''    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));

    GGML_UNUSED(backend);''','''#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    auto * state = static_cast<ggml_cuda_expert_backend *>(cuda_ctx);
    if (state->large_expert) {
        state->large_expert = false;
        ggml_cuda_set_device(state->device);
        if (state->ready == nullptr) {
            CUDA_CHECK(cudaEventCreateWithFlags(&state->ready, cudaEventBlockingSync | cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(state->ready, state->stream()));
        CUDA_CHECK(cudaEventSynchronize(state->ready));
    }
#endif
    // Preserve the usual synchronization and CUDA error checks.
    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));

    GGML_UNUSED(backend);''')
    s=change(s,'''    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;''','''#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    auto * state = static_cast<ggml_cuda_expert_backend *>(cuda_ctx);
    if (state->event_wait && ggml_graph_n_nodes(cgraph) > 0) {
        const ggml_tensor * first = ggml_graph_node(cgraph, 0);
        state->large_expert = first->op == GGML_OP_MUL_MAT_ID && first->src[2]->ne[1] >= 256;
    }
#endif
    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;''')
    return s
def make(name='event',control=False):
    work=here/'obj'/name
    work.mkdir(parents=True,exist_ok=True)
    file=work/'ggml-cuda.cu'
    code=release(original)
    file.write_text(code)
    (work/'cuda.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),code.splitlines(True),'a/'+unit,'b/'+unit)))
    if '--prepare' in sys.argv:return
    def run(args):subprocess.run(args,env=env,cwd=root,check=True)
    if not control:
        c=cmd(obj)
        c[c.index('-c')+1]=str(file)
        c[c.index('-o')+1]=str(work/'cuda.o')
        c[c.index('-MF')+1]=str(work/'cuda.d')
        c[1:1]=['-I'+str((lab/'source'/unit).parent)]
        run(c)
    out=here/name
    t=Path(target).name
    args=cmd(target)[2:-2]
    assert obj in args
    for i,a in enumerate(args):
        if a==obj and not control:args[i]=str(work/'cuda.o')
        if a==target:args[i]=str(work/t)
        if a.startswith('-Wl,--dependency-file='):args[i]='-Wl,--dependency-file='+str(work/'cuda-link.d')
        if a.startswith('-Wl,-rpath,'):args[i]=a.replace(r'\$','$')
    run(args)
    if control:
        assert sha(work/t)==sha(base/'lib'/t)
        print('Relink control matches installed CUDA library');return
    if not out.exists():shutil.copytree(here/'guard',out,symlinks=True)
    os.replace(work/t,out/'lib'/t)
    ld=subprocess.check_output(['ldd',str(out/'bin/llama-server')],env=env,text=True)
    assert all(p not in ld for p in ['not found','/opt/MATLAB/','/opt/llama/lib/'])
    (work/'ldd.txt').write_text(ld)
    (here/'iq4-event.patch').write_bytes((here/'iq4-guard.patch').read_bytes()+(work/'cuda.patch').read_bytes())
    print(name,sha(out/'lib'/t))
if __name__=='__main__':
    make('cudactl',True)
    make()

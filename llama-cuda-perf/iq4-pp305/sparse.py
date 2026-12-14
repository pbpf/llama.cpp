from pipeline import *
directory='ggml/src/ggml-cuda'
c='fattn.cu'
h='fattn-mma-f16.cuh'
tc='template-instances/fattn-mma-f16-instance-f16-f16-ncols1_4-ncols2_8.cu'
def contents(k):
    raw=(src/directory/k).read_text()
    assert raw==(lab/'source'/directory/k).read_text()
    return raw
def sparse():
    header=replace(contents(h),'(DKQ == 256 && DV == 256 && ncols1 == 8 && ncols2 == 8);','(DKQ == 256 && DV == 256 && (ncols1 == 4 || ncols1 == 8) && ncols2 == 8);')
    s=replace(contents(c),'GGML_ASSERT(ncols1 == 1 || ncols1 == 8);','GGML_ASSERT(ncols1 == 1 || ncols1 == 4 || ncols1 == 8);')
    s=replace(s,'                        n_queries % 8 != 0 ? flash_attn_mask_to_sparse_indices<8, true>  :','''                        ncols1 == 4 && n_queries % 4 != 0 ? flash_attn_mask_to_sparse_indices<4, true> :
                        ncols1 == 4        ? flash_attn_mask_to_sparse_indices<4, false> :
                        n_queries % 8 != 0 ? flash_attn_mask_to_sparse_indices<8, true>  :''')
    s=replace(s,'    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that','''    // Turing dispatches 32 query/head pairs per tile. For bounded attention
    // gather the union of the four queries and retain each individual mask.
    // Only use this path for prompt batches. The device keeps capacity for
    // the worst-case union even if adjacent queries have no shared keys.
    if (ncols1 == 4 && ncols2 == 8) {
        return cc == GGML_CUDA_CC_TURING && Q->ne[0] == 256 && V->ne[0] == 256 &&
               Q->ne[1] >= 256 && dst->src[5] == nullptr && mask && n_kv_max > 0 &&
               max_bias == 0.0f && logit_softcap == 0.0f && mask->ne[0] == K->ne[1] &&
               mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 && K->ne[1] >= 3LL*n_kv_max;
    }

    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that''')
    return {h:header,c:s}
def cuda(name,parent,changes,units):
    w=here/'obj'/name
    w.mkdir(exist_ok=True,parents=True)
    # Headers included by sibling headers need the same virtual include root.
    # This keeps pragma once effective when an experimental header is replaced.
    for original_header in (lab/'source'/directory).iterdir():
        if original_header.suffix not in ('.h','.cuh','.hpp','.inc') or not original_header.is_file():
            continue
        shadow=w/original_header.name
        if not shadow.exists() and original_header.name not in changes:
            shadow.symlink_to(original_header)
    patch=''
    for key,txt in changes.items():
        path=w/key
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_text(txt)
        patch+=''.join(difflib.unified_diff(contents(key).splitlines(True),txt.splitlines(True),f'a/{directory}/{key}',f'b/{directory}/{key}'))
    (w/'cuda.patch').write_text(patch)
    objects={}
    for unit in units:
        path=w/unit
        if unit not in changes:
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_text(contents(unit))
        rel=directory+'/CMakeFiles/ggml-cuda.dir/'+unit+'.o'
        args=cmd(rel)
        args[args.index('-c')+1]=str(path)
        output=w/(path.name+'.o')
        args[args.index('-o')+1]=str(output)
        args[args.index('-MF')+1]=str(output)+'.d'
        args[1:1]=['-I'+str(w),'-I'+str(lab/'source'/directory)]
        print(unit,flush=True)
        subprocess.run(args,cwd=root,env=env,check=True)
        objects[rel]=str(output)
    t='bin/libggml-cuda.so.1.2.0'
    target=Path(t).name
    assert sha(root/t)==sha(base/'lib'/target)
    args=cmd(t)[2:-2]
    assert all(k in args for k in objects)
    objects[t]=str(w/target)
    for i,a in enumerate(args):
        if a.startswith('-Wl,--dependency-file='):args[i]='-Wl,--dependency-file='+str(w/'cuda-link.d')
        if a.startswith('-Wl,-rpath,'):args[i]=a.replace(r'\$','$')
        if a in objects:args[i]=objects[a]
    subprocess.run(args,cwd=root,env=env,check=True)
    out=here/name
    if not out.exists():shutil.copytree(here/parent,out,symlinks=True)
    os.replace(w/target,out/'lib'/target)
    ld=subprocess.check_output(['ldd',str(out/'bin/llama-server')],env=env,text=True)
    assert all(p not in ld for p in ['not found','/opt/MATLAB/','/opt/llama/lib/'])
    (w/'ldd.txt').write_text(ld)
    prev=here/(parent+'.patch') if parent!='guard' else lab/'iq4-policy/iq4-guard.patch'
    (here/(name+'.patch')).write_bytes(prev.read_bytes()+patch.encode())
    subprocess.run(['git','-C',str(src),'apply','--check',str(here/(name+'.patch'))],env=env,check=True)
    print(name,sha(out/'lib'/target),flush=True)
if __name__=='__main__':cuda('sparse','pipe',sparse(),[c,tc])

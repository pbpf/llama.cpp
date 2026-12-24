from pathlib import Path
import re,subprocess
cuda=Path('fusion/ggml/src/ggml-cuda')
old=subprocess.check_output(['git','-C','fusion','show','previous:ggml/src/ggml-cuda/mmq.cuh'],text=True)
def between(s,left,right):
 a=s.index(left);return s[a:s.index(right,a)]
def change(s,key,val):
 assert s.count(key)==1,(key,s.count(key))
 return s.replace(key,val)
cfg=cuda/'mmq-config.cuh'
s=cfg.read_text().replace('defined(TURING_MMA_AVAILABLE)','defined(GGML_MMQ_TURING_MMA_AVAILABLE)')
s=change(s,'#define MMQ_DP4A_MAX_BATCH_SIZE',between(old,'#if defined(TURING_MMA_AVAILABLE) && !(', '#define MMQ_DP4A_MAX_BATCH_SIZE')+'#define MMQ_DP4A_MAX_BATCH_SIZE')
s=change(s,'|| turing_mma_available(cc)', '|| (turing_mma_available(cc) && !ggml_cuda_mmq_use_tu116_dp4a(cc))')
t='    if (blackwell_mma_available(cc)) {'
s=change(s,t,between(old,'    if (ggml_cuda_mmq_use_tu116_dp4a(cc)) {',t)+t)
t='#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA'
s=change(s,t,between(old,'#elif defined(GGML_CUDA_TU116_DP4A)',t)+t)
t='    return nbs_ids + nbs_x + GGML_PAD(nbs_y, config.nthreads*sizeof(int));'
s=change(s,t,between(old,'    const bool paired_y = ggml_cuda_mmq_use_tu116_dp4a','\n}'))
cfg.write_text(s)
p=cuda/'mmq.cuh'
s=p.read_text().replace('TURING_MMA_AVAILABLE','GGML_MMQ_TURING_MMA_AVAILABLE')
t='#include "mmq-load-tiles.cuh"\n#include "mmq-vec-dot.cuh"'
s=change(s,t,between(old,'#include "vecdotq.cuh"','\ntemplate <ggml_type type, int J, bool fallback, ggml_prec prec_src1> static __device__ __forceinline__ void ggml_cuda_mmq_write_back_dp4a').rstrip())
s=change(s,'    int * tile_x = tile_y + GGML_PAD(J*MMQ_TILE_Y_K, nwarps*warp_size);',between(old,'    constexpr int y_stride = GGML_PAD(J*MMQ_TILE_Y_K','\n\n#if defined(BLACKWELL_MMA_AVAILABLE)'))
l='            const int * by0 = y + ncols_y * (kb0 * qk / ne_block) * sz;'
r='            const int * by0 = y + ncols_y * ((kb0 * qk / ne_block) * sz + sz);'
s=change(s,between(s,l,r),between(old,l,r));p.write_text(s)
p=Path('fusion/src/llama-moe-cache.cpp')
s=p.read_text()
def combine(m):
 a,b=m.groups()
 if 'borrowed borrow' in a or 'see read_upload' in a:return a+b.rstrip()+'\n'
 if 'set_unit_input_scales' in a:return b[:b.index('            // zero and unfilled')]+a
 assert 'read_upload(w' in a
 return a
s=re.sub(r'<<<<<<< ours\n(.*?)=======\n(.*?)>>>>>>> theirs\n',combine,s,flags=re.S)
t='''                        uploads.push_back({ bank, fills[i].slot*expert_size, src, n*expert_size });
                    } else {'''
s=change(s,t,t[:-len('} else {')]+''' } else if (stage && !pins.has(w) && n*expert_size <= stage_size - staged) {
                        memcpy(stage + staged, src, n*expert_size);
                        ggml_backend_tensor_set_async(backend, bank, stage + staged, fills[i].slot*expert_size, n*expert_size);
                        staged += n*expert_size;
                    } else {'''.lstrip(' '))
s=change(s,'const int32_t * slots = group.dev.dev_newer ? nullptr', 'const int32_t * slots = (group.dev.dev_newer || p.is_borrowed(layer.ig)) ? nullptr')
p.write_text(s)

from pathlib import Path
from build import env
import subprocess

work=Path('obj/parallel')
src=(work/'llama-context.cpp').read_text()
start=src.index('    for (int64_t first = 0; first < n_expert; )')
end=src.index('    if (lctx->moe_cache) {\n        lctx->moe_cache->flush_uploads',start)
copy=src[start:end].replace('e <= last && lctx->moe_cache','e <= last')
copy=copy.replace('lctx->moe_cache->copy_experts(backend, src, dst, e, last)','cached(e,last)')
copy=copy.replace('!lctx->moe_cache->upload_experts(src, dst, next*expert_size, (e - next)*expert_size)','true')
copy=copy.replace('!(lctx->moe_cache && lctx->moe_cache->upload_experts(src, dst, offset, size))','true')
copy=copy.replace('ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + next*expert_size, ','upload(')
copy=copy.replace('ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, ','upload(')

cache=(work/'llama-moe-cache.cpp').read_text()
start=cache.index('    if (last < dst->ne[2] && used')
end=cache.index('    if (count == 0)',start)
trim=cache[start:end].replace('dst->ne[2]','n_expert').replace('used[','st.used[')
test='''#include <bits/stdc++.h>
using namespace std;
int main() {
    mt19937 rng(1337);
    constexpr int64_t n_expert=256;
    constexpr size_t expert_size=1024;
    struct {vector<bool> used;} st;
    st.used.resize(n_expert);
    for (int t=0;t<160000;++t) {
        bool copied[256]={},resident[256]={},padded[256]={};
        int begin=rng()%256, last=begin+1+rng()%(256-begin), count=last-begin;
        for (int j=0;j<256;j++) {
            st.used[j]=(int)(rng()%100)<t%102;
            resident[j]=rng()%5==0;
        }
'''+trim+'''
        const int end = begin + count;
        for (int j=begin;j<end;j++) copied[j]=padded[j]=true;
        auto cached=[&](int j,int last) {
            int k=j;
            while (k<=last && resident[k]) {
                assert(k<begin || k>=end);
                copied[k++]=true;
            }
            return k-j;
        };
        auto upload=[&](size_t off,size_t size) {
            assert(off+size<=256*expert_size);
            assert(begin==end || off+size<=begin*expert_size || off>=end*expert_size);
            for (size_t pos=off;pos<off+size;pos+=expert_size) {
                padded[pos/expert_size]=true;
                if (pos+expert_size<=off+size)copied[pos/expert_size]=true;
            }
        };
'''+copy+'''
        for (int j=0;j<256;j++) if (st.used[j]) {
            assert(copied[j]);
            if (j<255 && !st.used[j+1]) assert(padded[j+1]);
        }
    }
    puts("160000 random masks and windows preserve every expert and padding, with disjoint writes.");
}
'''
(work/'check.cc').write_text(test)
subprocess.run('g++ -O1 -fsanitize=address,undefined -no-pie check.cc -o check'.split(),cwd=work,env=env,check=True)
subprocess.run(['./check'],cwd=work,env=env,check=True)

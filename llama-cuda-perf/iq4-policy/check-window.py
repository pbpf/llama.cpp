from pathlib import Path
import subprocess,build
w=Path('obj/winblend')
s=(w/'llama-context.cpp').read_text()
s=s[s.index('    int64_t begin = 0;',s.index('    const bool prefetch = lctx->moe_cache &&')):]
s=s[:s.index('    if (lctx->moe_cache) {\n        lctx->moe_cache->flush_uploads')]
s=s.replace('prefetch ? lctx->moe_cache->take_window(backend, src, dst, begin) : 0','(begin = a, b)').replace('e <= last && lctx->moe_cache','e <= last').replace('lctx->moe_cache->copy_experts(backend, src, dst, e, last)','copy(e,last)').replace('!lctx->moe_cache->upload_experts(src, dst, next*expert_size, (e - next)*expert_size)','true').replace('!(lctx->moe_cache && lctx->moe_cache->upload_experts(src, dst, offset, size))','true').replace('ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + next*expert_size, ','upload(').replace('ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, ','upload(')
(w/'verify.cpp').write_text('''#include <bits/stdc++.h>
using namespace std;
int main(){
  mt19937 rng(1337);
  constexpr int64_t n_expert=256;
  constexpr size_t expert_size=1024;
  struct {vector<bool> used;} st;
  st.used.resize(n_expert);
  for(int t=0;t<120000;++t){
    bool copied[256]={},resident[256]={},padded[256]={};
    int a=rng()%256, b=a+rng()%(257-a);
    if(t%8==0)a=0;
    if(t%11==0)b=256;
    for(int j=0;j<256;j++){
      st.used[j]=(int)(rng()%100)<t%102;
      resident[j]=rng()%5==0;
      if(j>=a && j<b)copied[j]=padded[j]=true;
    }
    auto copy=[&](int j,int last){int k=j;while(k<=last&&resident[k])copied[k++]=true;return k-j;};
    auto upload=[&](size_t off,size_t size){
      assert(off+size<=256*expert_size);
      for(size_t pos=off;pos<off+size;pos+=expert_size){
        padded[pos/expert_size]=true;
        if(pos+expert_size<=off+size)copied[pos/expert_size]=true;
      }
    };
'''+s+'''
    for(int j=0;j<256;++j)if(st.used[j]){
      assert(copied[j]);
      if(j<255&&!st.used[j+1])assert(padded[j+1]);
    }
  }
  cout<<"120000 random windows, routing masks, cache runs and trailing MMQ padding checked"<<endl;
}''')
subprocess.run('g++ -O1 -fsanitize=address,undefined -no-pie verify.cpp -o verify'.split(),cwd=w,env=build.env,check=True)
subprocess.run(['./verify'],cwd=w,env=build.env,check=True)

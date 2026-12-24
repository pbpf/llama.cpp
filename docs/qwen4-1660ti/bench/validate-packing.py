from pathlib import Path
import subprocess
root=Path(__file__).resolve().parent
src=root.parent/'fusion/src'
s=(src/'llama-moe-cache.cpp').read_text()
core=s[s.index('            // Pack only selected'):s.index('            ggml_backend_event_record(p.stage_start.get()',s.index('            // Pack only selected'))]
ctx=(src/'llama-context.cpp').read_text()
copy=ctx[ctx.index('    // Keep the MMQ padding'):ctx.index('    if (lctx->moe_cache) {\n        lctx->moe_cache->flush_uploads',ctx.index('    // Keep the MMQ padding'))]
copy=copy.replace(' && lctx->moe_cache;',';').replace('lctx->moe_cache->copy_experts(backend, src, dst, e, last)','copy(e,last)').replace('!lctx->moe_cache->upload_experts(src, dst, next*expert_size, (e - next)*expert_size)','true').replace('!(lctx->moe_cache && lctx->moe_cache->upload_experts(src, dst, offset, size))','true')
copy=copy.replace('ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + next*expert_size, ','upload(').replace('ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, ','upload(')
old=(root/'window-old.cpp').read_text()
pre=old[:old.index('    int64_t begin')].replace('    if(t%8==0)a=0;', '    if(t%8==0)a=0;').replace('      if(j>=a && j<b)','      if(t%2==0 && j>=a && j<b)')
post=old[old.index('    for(int j=0;j<256;++j)if(st.used[j])'):]
s=pre+'''    uint16_t packed[256]={};
    int64_t begin = 0, end=0;
    if(t%2==1){
      auto used=st.used;
      for(int j=0;j<256;++j) if(rng()%20==0) used[j]=!used[j];
      auto host=[&](int j){return used[j]&&!resident[j];};
      struct run {size_t start,count;};
      struct {vector<run> stage_runs;int pack_runs;} p;
      p.pack_runs = rng()%128+1;
      size_t n=1+rng()%128;
      auto select_runs=[&](){
'''+core+'''
      };
      select_runs();
      int nbytes=0;
      for(auto &r:p.stage_runs){
        assert(r.start+r.count<=256 && r.count>0);
        for(size_t i=0;i<r.count;i++){
          const auto j=r.start+i;
          assert(!packed[j] && host(j));
          packed[j]=r.count-i;copied[j]=padded[j]=true;nbytes++;
        }
      }
      assert(nbytes<=int(n));
    }else{begin=a;end=b;}
'''+copy+post
d=root.parent/'logs'
(d/'test-pack.cpp').write_text(s)
subprocess.run(['g++','-O2','-std=c++17',str(d/'test-pack.cpp'),'-o',str(d/'test-pack')],check=True)
subprocess.run([str(d/'test-pack')],check=True)

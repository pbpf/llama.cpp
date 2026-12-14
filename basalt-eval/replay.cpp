// One batch of CPU experts per layer. No attention, GPU work, routing logits, or final sum.
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <fcntl.h>
#include <fstream>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>
#ifdef BASALT
#include "basalt/kernels/cpu/pool.hpp"
namespace bc=basalt::kernels::cpu;
#else
#include "ggml.h"
#include "ggml-cpu.h"
#endif
static void must(bool b){if(!b){perror("condition failed"); std::abort();}}
constexpr int L=40, K=8, N=191, H=2048, M=512;
using Ids=std::array<int32_t,K>;
using X=std::array<float,H>;
using Y=std::array<X,K>;
const char* name[]={"copy","original","sampling","long"};
struct Layer{
    int type[3]; size_t offset[3],size[3],stride,base;
#ifdef BASALT
    bc::NativeFmt fmt;
    bc::ExpertJobMulti jobs[K]{};
    alignas(64) uint8_t act[bc::kNativeActBytes];
    alignas(64) Y y{};
#else
    ggml_cgraph *graph;
    ggml_cplan plan;
    ggml_tensor *ids,*x,*out;
    std::vector<uint8_t> work;
#endif
};
static Layer layers[L];
static Ids routes[4][N][L];
static bool needed[L][256];
static X xs[N][L];
static const uint8_t *mem;
static float *run_layer(int i, const Ids &id, const X &x
#ifdef BASALT
,bc::ExpertPool &pool
#endif
){
    auto &l=layers[i];
#ifdef BASALT
    int n=0;
    for(int s=0;s<K;s++) if(id[s]>=0){
        auto &job=l.jobs[n++];
        job.nt=1;job.blob=mem+l.base+l.stride*id[s];
        job.nact[0]=l.act;job.out[0]=l.y[s].data();
    }
    if(n) {
        bc::native_quant_act(l.fmt,x.data(),l.act);
        pool.run_split_multi_native(l.fmt,l.jobs,n,true);
    }
    return l.y[0].data();
#else
    l.x->data=const_cast<float*>(x.data());
    l.ids->data=const_cast<int32_t*>(id.data());
    must(ggml_graph_compute(l.graph,&l.plan)==GGML_STATUS_SUCCESS);
    return static_cast<float*>(l.out->data);
#endif
}
int main(int argc, char**argv){
    must(argc==6);
    int fd=open(argv[1],O_RDONLY); must(fd>=0);
    struct stat st;must(fstat(fd,&st)==0);
    mem=(const uint8_t*)mmap(nullptr,st.st_size,PROT_READ,MAP_SHARED,fd,0);
    must(mem!=MAP_FAILED);
    const int nth=atoi(argv[2]),ntok=atoi(argv[3]),rotation=atoi(argv[4]);
    const std::string save=argv[5];
    must(ntok>=1&&ntok<=N&&nth>=2);
    for(int c=0;c<4;++c){
        std::ifstream in(std::string(name[c])+".ids",std::ios::binary);
        must(bool(in.read((char*)routes[c],sizeof routes[c])));
        for(int t=0;t<ntok;t++) for(int i=0;i<L;i++) for(int e:routes[c][t][i]) if(e>=0)needed[i][e]=true;
    }
    std::mt19937 gen(459);
    std::normal_distribution<float> normal(0.f,1.f);
    for(auto& token:xs)for(auto& x:token)for(auto &v:x)v=normal(gen);
    std::ifstream in("layers.txt");size_t pos=0;
    unsigned long pages=0;
    for(int i=0;i<L;i++){
        auto& l=layers[i];int idx;in>>idx;must(idx==i);
        for(int& ty:l.type)in>>ty;
        for(auto& off:l.offset)in>>off;
        for(auto& sz:l.size)in>>sz;
        l.stride=l.size[0]+l.size[1]+l.size[2];l.base=pos;pos+=256*l.stride;
        for(int e=0;e<256;e++)if(needed[i][e]){
#ifdef BASALT
            for(size_t u=0;u<l.stride;u+=4096)pages+=mem[l.base+e*l.stride+u];
#else
            for(int q=0;q<3;q++) {
                auto a=l.offset[q]+e*l.size[q];
                for(size_t u=0;u<l.size[q];u+=4096)pages+=mem[a+u];
                // Tensor data begins on a 32-byte boundary and can end in another VM page.
                pages+=mem[a+l.size[q]-1];
            }
#endif
        }
    }
    fprintf(stderr,"page check %lu\n",pages);
#ifdef BASALT
    const char *engine="basalt";
    bc::ExpertPool pool(nth-1); // the caller also drains tasks
    for(auto& l:layers){
        std::string err;
        if(!bc::native_fmt(l.type[0],l.type[2],H,M,l.fmt,err,0.f,l.type[1])){fprintf(stderr,"%s\n",err.c_str());return 1;}
        must(l.fmt.bytes==l.stride && l.fmt.up_off==l.size[0] && l.fmt.down_off==l.size[0]+l.size[1]);
    }
#else
    const char *engine="llama";
    ggml_cpu_init();
    auto par=ggml_threadpool_params_default(nth);
    auto *pool=ggml_threadpool_new(&par);
    auto *ctx=ggml_init({64u<<20,nullptr,false});
    for(auto& l:layers){
        ggml_set_no_alloc(ctx,true);
        ggml_tensor *w[3];
        for(int j=0;j<3;j++){
            w[j]=ggml_new_tensor_3d(ctx,ggml_type(l.type[j]),j<2?H:M,j<2?M:H,256);
            w[j]->data=const_cast<uint8_t*>(mem+l.offset[j]);
            must(w[j]->nb[2]==l.size[j]);
        }
        l.x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,H,1);
        l.ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,K,1);
        ggml_set_no_alloc(ctx,false);
        auto *up=ggml_mul_mat_id(ctx,w[1],l.x,l.ids);
        auto *gate=ggml_mul_mat_id(ctx,w[0],l.x,l.ids);
        auto *ff=ggml_swiglu_split(ctx,gate,up);
        l.out=ggml_mul_mat_id(ctx,w[2],ff,l.ids);
        l.graph=ggml_new_graph_custom(ctx,32,false);
        ggml_build_forward_expand(l.graph,l.out);
        l.plan=ggml_graph_plan(l.graph,nth,pool);
        l.work.resize(l.plan.work_size);l.plan.work_data=l.work.data();
        must(l.plan.n_threads==nth);
    }
#endif
    auto step=[&](int c,int t,int i){
        return run_layer(i,routes[c][t][i],xs[t][i]
#ifdef BASALT
        ,pool
#endif
        );
    };
    for(int t=0;t<12;t++)for(int i=0;i<L;i++)step(t%4,t%ntok,i);
    for(int o=0;o<4;++o){
        int c=(o+rotation)%4;
        rusage r0{},r1{};
        getrusage(RUSAGE_SELF,&r0);
        auto before=std::chrono::steady_clock::now();
        for(int t=0;t<ntok;t++)for(int i=0;i<L;i++)step(c,t,i);
        double elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-before).count();
        getrusage(RUSAGE_SELF,&r1);
        printf("%s\t%s\t%d\t%d\t%.6f\t%ld\t%ld\n",engine,name[c],nth,ntok,elapsed/ntok,r1.ru_majflt-r0.ru_majflt,r1.ru_minflt-r0.ru_minflt);fflush(stdout);
    }
    if(save!="-"){
        std::ofstream out(save,std::ios::binary);
        for(int c=0;c<4;c++)for(int i=0;i<L;i++){
            float* y=step(c,0,i);
            for(int s=0;s<K;s++)if(routes[c][0][i][s]>=0)out.write((char*)(y+s*H),H*sizeof(float));
        }
    }
#ifndef BASALT
    ggml_threadpool_free(pool);
    ggml_free(ctx);
#endif
}

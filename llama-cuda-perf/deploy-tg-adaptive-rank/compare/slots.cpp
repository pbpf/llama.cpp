#include <bits/stdc++.h>
using namespace std;
#define GGML_ASSERT(b) assert(b)
#define GGML_ABORT(s) abort()
#include "../../tg-rank-study/actual-policy.inc"

int main(int argc, char ** argv) {
    array<moe_cache_lru,3> caches;
    vector<moe_cache_lru::fill> fills,cpu;
    int map[40][256];
    uint32_t acc[40]={};
    bool mtp=argc<2 || atoi(argv[1]);
    bool adaptive=argc<3 || atoi(argv[2]);
    for (int g=0;g<3;g++) {
        auto &c=caches[g];
        c.init(41,256,mtp ? (g==1 ? 269:83) : (g==1 ? atoi(argv[3]):atoi(argv[4])));
        c.adaptive=adaptive;
    }
    for (int i=0;i<40;i++) {
        auto &c=caches[(i>=8)+(i>=32)];
        c.slot_map[i]=map[i];
        fill_n(map[i],256,c.n_slots);
    }
    int n,i;
    long long h=0,m=0,p=0,u=0;
    auto run=[&](int il,int n,int * ids) {
        assert(il>=0 && il<40 && n>0 && n<=256 && n%8==0);
        const int g=(il>=8)+(il>=32);
        auto &c=caches[g];
        const bool full=c.n_filled==c.n_slots;
        int old[256];copy_n(map[il],256,old);
        int64_t covered=0;
        for(int j=0;j<n;j++)covered+=old[ids[j]]<c.n_slots;
        auto n_cpu=[&](size_t miss) {
            uint64_t a=(full?58982:0)*miss+acc[il];
            acc[il]=a&65535;
            return size_t(a>>16);
        };
        size_t hits=0;
        assert(c.plan(il,ids,n,n/8,8,8,n_cpu,fills,cpu,hits,0.0f));
        assert(c.uniq.size()==hits+fills.size()+cpu.size());
        if (adaptive && full && n<=16)assert(fills.size()<=size_t(n/8));
        for(int token=0;token<n;token+=8) {
            int seen[8];fill_n(seen,8,-1);
            for(int k=0;k<8;k++) {
                int e=ids[token+k],s=map[il][e];
                if(s<c.n_slots) {
                    assert(c.key_of[s]==il*256+e);
                    assert(old[e]>=c.n_slots || old[e]==s);
                } else {
                    assert(old[e]>=c.n_slots);
                    assert(count_if(cpu.begin(),cpu.end(),[&](auto f){return f.slot==s && f.expert==e;})==1);
                    int z=s-c.n_slots;
                    assert(z>=0 && z<8 && (seen[z]<0 || seen[z]==e));
                    seen[z]=e;
                }
            }
        }
        if(n<=64) {h+=hits;m+=cpu.size()+fills.size();p+=cpu.size();u+=fills.size();}
        if(argc>1)printf("%d %d %zu %zu %zu %lld\n",il,n,hits,cpu.size(),fills.size(),(long long)covered);
    };
    int ids[256];
    if(argc>1) {
        while(fread(&i,4,1,stdin)==1){
            assert(fread(&n,4,1,stdin)==1 && n>0 && n<=256);
            assert(fread(ids,4,n,stdin)==size_t(n));
            run(i,n,ids);
        }
        fprintf(stderr,"%lld %lld %lld %lld\n",h,m,p,u);
    } else {
        mt19937 rng(904);
        for(int j=0;j<80000;j++) {
            n= j%17==0 ? 32 : j%5==0 ? 8 : 16;
            i=rng()%40;
            for(int k=0;k<n;k++){
                ids[k]=j%4==0 && k>=8?ids[k-8]:int(rng()%(j%7==0?8:256));
            }
            run(i,n,ids);
        }
        puts("80000 single-token, paired and four-token plans passed");
    }
}

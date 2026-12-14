#include <bits/stdc++.h>
#define GGML_ASSERT(b) assert(b)
#define GGML_ABORT(s) abort()
#include "actual-policy.inc"
int main() {
    std::mt19937 rng(391);
    int ncase=0;
    for (int capacity : {8, 9, 86, 277, 542, 778}) {
        moe_cache_lru c;
        c.init(4,256,capacity);
        c.adaptive=true;
        int maps[4][256];
        for(int il=0;il<4;il++) {
            c.slot_map[il]=maps[il];
            std::fill_n(maps[il],256,capacity);
        }
        std::vector<moe_cache_lru::fill> fills,cpu;
        int ids[8]={};
        for (int t=0;t<16000;t++) {
            int il= t%16==0 ? 0 : int(rng()%4);
            for(int j=0;j<8;j++)ids[j]= t%16==0 ? j : int(rng()%(t%3?16:256));
            bool full=c.n_filled==capacity;
            std::set<int> old,active(ids,ids+8);
            for(int e:active)if(maps[il][e]<capacity)old.insert(e);
            size_t h=0;
            bool ok=c.plan(il,ids,8,1,8,8,[&](size_t n){return full ? n*9/10 : 0ul;},fills,cpu,h,0);
            assert(ok && old.size()==h && h+cpu.size()+fills.size()==active.size());
            if(full)assert(fills.size()<=1);
            std::set<int> used_slots;
            for (const auto &f:cpu) {
                assert(f.slot>=capacity && f.slot<capacity+8);
                assert(used_slots.insert(f.slot).second);
            }
            int present=0;
            for(int j=0;j<capacity;j++)if(c.key_of[j]>=0){
                auto key=c.key_of[j];
                assert(maps[key/256][key%256]==j);
                ++present;
            }
            assert(present==c.n_filled);
            for(auto e:active){
                int p=maps[il][e];
                if(p<capacity)assert(c.key_of[p]==il*256+e);
                else assert(!old.count(e) && std::count_if(cpu.begin(),cpu.end(),[&](auto f){return f.expert==e && f.slot==p;})==1);
            }
            ++ncase;
        }
    }
    std::cout<<ncase<<" plans, slots, collisions, repeated ids and complete hit sets checked\n";
}

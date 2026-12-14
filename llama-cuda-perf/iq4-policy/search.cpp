#include <bits/stdc++.h>
using namespace std;
#define GGML_ASSERT(b) assert(b)
#define GGML_ABORT(s) abort()
struct Config {
    float decay, life, bonus, rank;
    int cut;
    float lo,hi;
} cfg;
#include "search.inc"
struct Row { int fresh,tag,i,n; int id[256]; };
struct Stats {
    double hit=0, cpu=0, dma=0, us=0, n=0, n_calls=0;
    int loads=0;
    void update(int type,int h,int c,int u) {
        // Relative screening proxy, not a measurement. The penalty for a
        // single upload is larger for layers with few CPU experts.
        static double cost0[]={121,140,194,248,309,372,445,515,595};
        static double cost1[]={0,295,315,320,333,363,405,457,531};
        const int size[]={1703936};
        n+=h+c+u;hit+=h;cpu+=double(c)*size[type];dma+=double(u)*size[type];loads+=u;
        int m=c+u;
        us+=(u>1?max(cost0[c]+50.0,85.0+u*239.0):u==1?cost1[m]:cost0[m]);
        n_calls++;
    }
    void output() {
        if(!n){printf(" nan nan nan nan nan"); return;}
        printf(" %.5f %.5f %.5f %.5f %.5f",100.*hit/n,40*cpu/1e6/n_calls,40*dma/1e6/n_calls,40*us/1e3/n_calls,40*loads/n_calls);
    }
};
int main(int argc,char**argv) {
    ifstream in(argv[1],ios::binary);
    vector<Row> rows;
    Row row{};
    while(in.read((char*)&row,16)) {
        assert(row.n>0 && row.n<=256 && row.i>=0 && row.i<40);
        if(!in.read((char*)row.id,row.n*4))abort();
        rows.push_back(row);
    }
    assert(rows.size()>7600);
    vector<moe_cache_lru::fill> fills, cpu;
    int slot_map[40][256];
    uint32_t acc[40];
    while(cin>>cfg.decay>>cfg.life>>cfg.bonus>>cfg.rank>>cfg.cut>>cfg.lo>>cfg.hi) {
        moe_cache_lru c;
        Stats sts[5];
        for (const Row &r:rows) {
            if(r.fresh) {
                c={};
                fill_n(acc,40,0);
                c.init(41,256,atoi(argv[2]));
                for(int i=0;i<40;++i) {
                    c.slot_map[i]=slot_map[i];
                    fill_n(slot_map[i],256,c.n_slots);
                }
                c.adaptive=true;
            }
            int g=0;
            size_t hit=0;
            auto n_cpu=[&](size_t m) {
                uint64_t a=(c.n_filled==c.n_slots?58982:0)*m+acc[r.i];
                acc[r.i]=a&65535;
                return size_t(a>>16);
            };
            bool ok=c.plan(r.i,r.id,r.n,r.n/8,8,8,n_cpu,fills,cpu,hit,0);
            assert(ok);
            if(r.tag<0)continue;
            assert(hit+fills.size()+cpu.size()==8);
            sts[r.tag].update(g,hit,cpu.size(),fills.size());
            sts[4].update(g,hit,cpu.size(),fills.size());
            if(argc>3){
                fprintf(stderr,"%d %d %zu %zu %zu\n",r.tag,r.i,hit,cpu.size(),fills.size());
                for(int k=0;k<8;k++){
                    int s=slot_map[r.i][r.id[k]];
                    if(s<c.n_slots)assert(c.key_of[s]==r.i*256+r.id[k]);
                    else assert(std::count_if(cpu.begin(),cpu.end(),[&](auto f){return f.expert==r.id[k];})==1);
                }
            }
        }
        printf("%.3f %.3f %.3f %.3f %d %.3f %.3f",cfg.decay,cfg.life,cfg.bonus,cfg.rank,cfg.cut,cfg.lo,cfg.hi);
        for(auto &s:sts)s.output();
        puts("");
    }
}

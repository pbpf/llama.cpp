import build
from build import src,here
from pathlib import Path
import sys,subprocess,itertools
f='llama-moe-cache.cpp'
base=(src/'src'/f).read_text()
def modify(cfg=None):
    decay,life,bonus,rank,cut,lo,hi=cfg or ('cfg.decay','cfg.life','cfg.bonus','cfg.rank','cfg.cut','cfg.lo','cfg.hi')
    def fl(x):return f'{float(x)}f' if type(x)!=str else x
    s=base
    def sub(x,y):
        nonlocal s
        assert s.count(x)==1,x
        s=s.replace(x,y)
    sub('std::exp2(-age/16.0f)',f'std::exp2(-age/{fl(decay)})')
    if life!=0:
        sub('const double  score = std::ldexp((double) age, -c); // age/2^class',f'''// In the adaptive host path compare the age and decayed heat in log2 space.
            // Only inspect the oldest unselected slot of each existing class.
            const double score = adaptive && {fl(life)} > 0.0f
                ? (double) age + (n_class - 1 - c)*{fl(life)}
                : std::ldexp((double) age, -c);''')
    if bonus!=0:
        sub('        misses.clear();\n        for (int32_t e : uniq) {','''        misses.clear();
        int32_t rank = 0;
        for (int32_t e : uniq) {''')
        sub('            use(il, key);\n            if (slots[e]',f'''            use(il, key);
            if (adaptive && n_tokens == 1 && n_used == 8) {{
                crf[key] += {fl(bonus)}*((7 - rank)/7.0f);
                ++rank;
            }}
            if (slots[e]''')
    sub('count >= 5 ? 0.825f : 2.4f*(5 - count)',f'count >= {cut} ? {fl(hi)} : {fl(lo)}*({cut} - count)')
    sub('1.0f + (7 - pos)/7.0f',f'1.0f + {fl(rank)}*((7 - pos)/7.0f)')
    return s
def extract(s):
    return s[s.index('struct moe_cache_lru {'):s.index('using llama_moe_cache_scales')]
def setup():
    Path('search.inc').write_text(extract(modify()))
    main=Path('../tg-rank-study/sim.cpp').read_text()
    s=main[:main.index('struct Config')]+'''struct Config {
    float decay, life, bonus, rank;
    int cut;
    float lo,hi;
} cfg;
#include "search.inc"
'''+main[main.index('struct Row'):]
    s=s[:s.index('        // Estimate only')]+'''        // Relative screening proxy, not a measurement. The penalty for a
        // single upload is larger for layers with few CPU experts.
        static double cost0[]={121,140,194,248,309,372,445,515,595};
        static double cost1[]={0,295,315,320,333,363,405,457,531};
        const int size[]={1703936};
'''+s[s.index('        n+=h'):]
    s=s[:s.index('    while(cin')]+'''    while(cin>>cfg.decay>>cfg.life>>cfg.bonus>>cfg.rank>>cfg.cut>>cfg.lo>>cfg.hi) {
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
'''+s[s.index('            auto n_cpu'):]
    s=s.replace('if(argc>2)','if(argc>3)')
    s=s[:s.index('        printf("%d')]+'''        printf("%.3f %.3f %.3f %.3f %d %.3f %.3f",cfg.decay,cfg.life,cfg.bonus,cfg.rank,cfg.cut,cfg.lo,cfg.hi);
'''+s[s.index('        for(auto &s:sts)'):]
    Path('search.cpp').write_text(s)
    subprocess.run(['g++','-O3','-march=native','-std=c++17','search.cpp','-o','search'],env=build.env,check=True)
    with open('choices','w') as out:
        print(16,0,0,1,5,2.4,.825,file=out)
        for half,life,b,r,cut,bar,h in itertools.product([5,12,24],[0,4,12],[0,1.2],[.5,2.5],[4,5,6],[1.25,3.5],[.45,1.35,2.5]):
            print(half,life,b,r,cut,bar*(1+r/2),h*(1+r/2),file=out)
if __name__=='__main__':setup()

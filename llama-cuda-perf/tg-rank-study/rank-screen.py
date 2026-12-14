"""Screen rank weighting for both ongoing heat and the current transfer decision."""
from pathlib import Path
from itertools import product
from statistics import mean
import sys
if len(sys.argv)==1:
    code=Path('sim-alt.inc').read_text()
    start=code.index('            const double score = cfg.power')
    end=code.index('            if (score > res_score)',start)
    code=code[:start]+'''            const double score = std::ldexp(double(age),-c);
'''+code[end:]
    code=code.replace('        for (int32_t e : uniq) {','''        int rank = 0;
        float bonus[256];
        for (int32_t e : uniq) {''',1)
    code=code.replace('            use(il, key);','''            use(il, key);
            const float priority = (n_tokens==1 && cfg.threshold) ? (7-rank)/7.f : 0.f;
            ++rank;
            crf[key] += cfg.power*priority;
            bonus[e] = 1.0f + cfg.min*priority;''',1)
    code=code.replace('score,crf[make_key(il,e)]','score,crf[make_key(il,e)]*bonus[e]')
    code=code.replace(' && (m>=cfg.threshold || score>=cfg.min)','')
    for e in ['a','b']:
        code=code.replace('crf[make_key(il, '+e+')];','crf[make_key(il, '+e+')]*bonus['+e+'];')
    Path('sim-rank.inc').write_text(code)
    Path('sim-rank.cpp').write_text(Path('sim-alt.cpp').read_text().replace('sim-alt.inc','sim-rank.inc'))
    with open('rank.configs','w') as f:
        print(0,0,0,128,0,0,0,file=f)
        print(5,2,0,48,0,0.9,0,file=f)
        for half,power,boost,bar,high in product([8,16,32],[0,2,6],[0,1,3],[1,1.6,2.5],[0,0.55]):
            if not power and not boost and half==8:continue
            print(5,2,power,half,high*(1+boost/2),bar*(1+boost/2),boost,file=f)
else:
    sets=[[list(map(float,l.split())) for l in Path(path).read_text().splitlines()] for path in sys.argv[1:]]
    def delta(r,d,j):return [r[k+j]-d[k+j] for k in range(7,27,5)]
    rows=[]
    for trial in zip(*sets):
        hits,cpu,uploads,cost,fills=[sum((delta(r,d[0],j) for r,d in zip(trial,sets)),[]) for j in range(5)]
        rows.append((mean(cost),mean(hits),min(hits),mean(uploads),trial[0][:7],hits))
    def show(i):
        print(' '.join('%g'%x for x in i[4]),' '.join('%+.3f'%x for x in i[:4]),'hit changes',','.join('%+.1f'%x for x in i[5]))
    show(rows[1])
    for i in sorted(rows)[:5]:show(i)
    for i in sorted(rows,key=lambda j:j[0]+max(0,-j[2])*.1+.01*max(0,j[3]-5))[:5]:show(i)
    for i in sorted(rows,key=lambda j:-j[1])[:2]:show(i)

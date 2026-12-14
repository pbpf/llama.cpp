from pathlib import Path
from itertools import product
from statistics import mean
import sys
if len(sys.argv)==1:
    s=Path("sim-policy.inc").read_text().replace('const double  score = std::ldexp((double) age, -c*cfg.power);','''const double score = cfg.power == 0 ? (age+1.)/crf[key] : cfg.power==2 ? (age+1.)/std::sqrt(crf[key]) :
                                  cfg.power==3 ? (age+1.)/(1+crf[key]) : std::ldexp(double(age),-c);''')
    s=s.replace('const float bar = m>=cfg.threshold ? cfg.ratio : cfg.low;', '''const float bar = m>=cfg.threshold ? cfg.ratio : cfg.low*(cfg.threshold-m);''')
    s=s.replace('score>=cfg.min','(m>=cfg.threshold || score>=cfg.min)')
    Path('sim-alt.inc').write_text(s)
    src=Path('sim.cpp').read_text().replace('sim-policy.inc','sim-alt.inc')
    src=src.replace('158,155,224,301,379,454,540,629,732','154,148,190,253,318,382,452,525,604').replace('0,316,332,350,354,427,508,599,685','0,313,340,370,390,390,435,503,589')
    Path('sim-alt.cpp').write_text(src)
    with open('alt.configs','w') as f:
        print('0 0 1 128 0 0 0',file=f)
        for th,fl,p,h,r,lo,mn in product([5,6],[2,4],[0,1,2,3],[12,24,48],[0,0.5],[0.4,0.65,0.9,1.25,1.65],[0,2.4]):
            print(th,fl,p,h,r,lo,mn,file=f)
else:
    sets=[[list(map(float,l.split())) for l in Path(path).read_text().splitlines()] for path in sys.argv[1:]]
    def delta(r,d,j):return [r[k+j]-d[k+j] for k in range(7,27,5)]
    rows=[]
    for trial in zip(*sets):
        result=[sum((delta(r,d[0],j) for r,d in zip(trial,sets)),[]) for j in range(5)]
        hits,cpu,upload,cost,fills=result
        rows.append((mean(cost)+max(0,-min(hits))*.06,mean(cost),mean(hits),min(hits),mean(upload),trial[0][:7],hits,cost))
    for i in sorted(rows)[:8]:
        print(' '.join('%g'%x for x in i[5]),' '.join('%+.3f'%x for x in i[1:5]),'hit changes',','.join('%+.1f'%x for x in i[6]))

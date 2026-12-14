import statistics as st
from pathlib import Path
def rank():
    rows=[[list(map(float,row.split())) for row in Path(f'search-{n}').read_text().splitlines()] for n in [1280,896]]
    def avg(j,ab):return st.mean(r[j] for r in ab)
    scores=[]
    for a,b in zip(*rows):
        assert a[:7]==b[:7]
        scores.append((a[:7],*[avg(j,(a,b)) for j in (22,23,24,25,27,28,29,30)]))
    return scores
if __name__=='__main__':
    z=rank()
    def show(r):print(r[0],' '.join('%.2f'%v for v in r[1:]))
    show(z[0])
    for r in sorted(z,key=lambda k:k[4]+k[8])[:5]:show(r)
    for r in sorted(z,key=lambda k:k[4]+k[8]+.025*(k[3]+k[7]))[:3]:show(r)
    for r in sorted(z,key=lambda k:-k[1])[:3]:show(r)

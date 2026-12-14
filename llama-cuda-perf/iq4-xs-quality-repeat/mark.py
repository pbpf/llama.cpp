from pathlib import Path
import sys,json
from blind import pairs
def grades():
    p=Path('grades.jsonl')
    data=list(map(json.loads,p.read_text().splitlines())) if p.exists() else []
    d={x['id']:x for x in data}
    assert len(d)==len(data)
    return d
if __name__=='__main__':
    old=grades()
    valid={i for i,t,a,b in pairs()}
    for s in sys.stdin:
        if not s.strip():continue
        raw,score,note=s.strip().split(maxsplit=2)
        i=int(raw)
        assert i in valid and i not in old and len(score)==2 and set(score)<=set('012')
        row=dict(id=i,A=int(score[0]),B=int(score[1]),note=note)
        with Path('grades.jsonl').open('a') as f:print(json.dumps(row,ensure_ascii=False),file=f)
        old[i]=row
    print('graded',len(old),'available',sorted(valid-set(old)))

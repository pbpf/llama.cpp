from pathlib import Path
from hashlib import sha256
import json, secrets,sys
plan=json.loads(Path('plan.json').read_text())
def key(x):return x['mode']+'/'+x['case']
def digest(body):
    return sha256(json.dumps(body,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def labels():
    p=Path('.order.json')
    if not p.exists():
        masks={key(t):secrets.choice([['qk','iq'],['iq','qk']]) for t in plan}
        with p.open('x') as f:json.dump(masks,f)
    return json.loads(p.read_text())
def read(n):
    p=Path(n+'.jsonl')
    rows=list(map(json.loads,p.read_text().splitlines())) if p.exists() else []
    data={key(row):row for row in rows}
    assert len(rows)==len(data)
    return data
def pairs():
    order=labels()
    data={n:read(n) for n in ('qk','iq')}
    for j,t in enumerate(plan,1):
        k=key(t)
        if not all(k in d for d in data.values()):continue
        a,b=[data[n][k] for n in order[k]]
        assert a['request_sha256']==b['request_sha256']==digest(t['body'])
        assert a['prompt_tokens']==b['prompt_tokens']
        assert a['variant']!=b['variant']
        yield j,t,a,b
if __name__=='__main__':
    args=sys.argv[1:]
    labels()
    for j,t,a,b in pairs():
        if str(j) in args or t['case'] in args:
            print(j,key(t),t['reference'])
            for letter,r in zip('AB',[a,b]):
                print(letter,r['finish'],r['content'],sep='\n')

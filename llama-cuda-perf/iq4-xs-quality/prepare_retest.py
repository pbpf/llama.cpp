"""Repeat every primary pair with a split core result at two new seeds."""
from pathlib import Path
import json,shutil,hashlib
from mark import grades
from blind import plan
d=Path('../iq4-xs-quality-repeat')
def prepare():
    scores=grades()
    assert 20<=len(scores) and set(range(1,21))<=set(scores)
    cases=[i for i in range(1,21) if (scores[i]['A']>0)!=(scores[i]['B']>0)]
    print('Core disagreements',cases)
    if not cases:return
    d.mkdir(exist_ok=False)
    for filename in ['benchmark.py','record.sh','run.py','suite.py','metadata.json','blind.py','mark.py','status.py','rubric.md','check_format.py','random_checks.py','code_checks.py']:
        shutil.copy2(filename,d)
    pairs=[]
    for i in cases:
        for seed in [73,191]:
            t=plan[i-1]
            pairs.append({**t,'mode':f'seed{seed}','body':{**t['body'],'seed':seed}})
    (d/'plan.json').write_text(json.dumps(pairs,ensure_ascii=False,indent=2))
    (d/'start.sh').write_text(Path('start.sh').read_text().replace('suite.py qk iq','suite.py iq qk'))
    (d/'plan.sha256').write_text(hashlib.sha256((d/'plan.json').read_bytes()).hexdigest()+'  plan.json\n')
    print('Repeats',len(pairs),'per model')
if __name__=='__main__':prepare()

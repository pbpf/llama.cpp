from cases import CASES, SAMPLED
from pathlib import Path
import json
DIRECT= SAMPLED | {'matrix-index','modular','interval-code','json-sum','table-constraint','simplex'}
def requests():
    for mode in ['preset','direct']:
        for name,cat,prompt,ref,_ in CASES:
            if mode=='direct' and name not in DIRECT: continue
            body={'model':'Qwen4-35B-A3B-text-think','messages':[{'role':'user','content':prompt}],
                'temperature':0.7 if mode=='preset' else 0.0,'top_p':0.95,'top_k':20,
                'max_tokens':16384,'seed':17 if mode=='preset' else 42,'cache_prompt':False}
            if mode=='direct':body['chat_template_kwargs']={'enable_thinking':False}
            yield dict(mode=mode,case=name,category=cat,body=body,reference=ref)
if __name__=='__main__':
    rows=list(requests())
    print(len(rows), 'per model', [x['case'] for x in rows if x['mode']=='direct'])
    Path('plan.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))

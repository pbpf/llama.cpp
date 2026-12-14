"""Run in primary directory after independent repeat pair grades are recorded."""
import json,sys,os,subprocess
from pathlib import Path
here=Path(__file__).resolve().parent
out=here.parent/'iq4-xs-quality-repeat'
os.chdir(out)
sys.path.insert(0,str(out))
from blind import pairs,plan
from mark import grades
def report():
    subprocess.run(['sha256sum','-c','plan.sha256'],check=True)
    scores=grades()
    assert len(scores)==len(plan)==len(list(pairs()))
    orig=json.loads((here/'plan.json').read_text())
    baseline={item['case']:item['body'] for item in orig if item['mode']=='preset'}
    pre=sorted(out.glob('*.before'))[-1]
    assert pre.read_bytes()==pre.with_suffix('.after').read_bytes()==next(here.glob('*.before')).read_bytes()
    for n in ['iq','qk']:
        rt=json.loads(Path(n+'.runtime.json').read_text())
        old=json.loads((here/(n+'.runtime.json')).read_text())
        for d in (rt,old):
            del d['pid']
            d['command'][d['command'].index('--port')+1]='port'
        assert rt==old
    summary=['# 主测分歧题复测','',
             '对开启思考时只有一版核心正确的题目，用种子 73 和 191 复查。问题、模板、参数均沿用主测，只更换随机种子，并反转两版测试顺序。复测仍按题随机交换显示位置后判分。这里的定向样本不计入主测总分。','',
             '|题目|种子|Q4_K_M|IQ4_XS|说明|','|---|---:|---|---|---|']
    answers=[]
    grade=['未通过','仅核心','完整']
    for j,t,a,b in pairs():
        assert {**t['body'],'seed':17}==baseline[t['case']]
        assert a['reason_chars'] and b['reason_chars'] and a['finish']==b['finish']=='stop'
        marks=scores[j];note=marks['note']
        grades_by_model={}
        for r,l in zip([a,b],'AB'):
            m=r['variant']
            note=note.replace('['+l+']',m)
            grades_by_model[m]=grade[marks[l]]
        title={'matrix-index':'矩阵索引','synthesis':'工程交接','long-records':'长档案检索'}[t['case']]
        label=[title,str(t['body']['seed']),grades_by_model['Q4_K_M'],grades_by_model['IQ4_XS'],note]
        summary.append('| '+' | '.join(label)+' |')
        answers+=['','## '+title+' · 种子 '+label[1],'',note,'']
        for r in sorted((a,b),key=lambda x:x['variant'],reverse=True):
            answers.extend(['### '+r['variant'],'','~~~~text',r['content'],'~~~~',''])
    print('\n'.join(summary))
    (here/'repeat.md').write_text('\n'.join(summary+answers))
if __name__=='__main__':report()

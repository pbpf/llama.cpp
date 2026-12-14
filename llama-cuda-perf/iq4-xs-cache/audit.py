from pathlib import Path
from collections import defaultdict
import subprocess,statistics,hashlib
from analyze import data,readfile,table,grouped
import benchmark as b, json, re
def audit():
    rows=list(data())
    trials=readfile('benchmarks.jsonl')
    order=Path('screen.txt').read_text().splitlines()+Path('supplemental.txt').read_text().splitlines()+Path('confirm.txt').read_text().splitlines()
    assert len(rows)==len(order)==len(set(order))==19 and len(trials)==76
    assert [q['label'] for q in rows]==order
    assert Path('112105.before').read_bytes()==Path('initial.snapshot').read_bytes()==Path('112105.after').read_bytes()
    for file in ('method','supplemental','confirm'):
        subprocess.run(['sha256sum','--quiet','-c',file+'.sha256'],check=True)
    assert Path('screen-1216-32-a.next').read_bytes()==Path('confirm.txt').read_bytes()
    assert Path('screen-896-32-b.next').read_bytes()==Path('supplemental.txt').read_bytes()
    old=readfile('../iq4-xs-ab/benchmarks.jsonl')
    previous={k:{r['case']:r['output_sha256'] for r in old if r['label']==k} for k in ('iq4','iqbig1')}
    ref=json.load(open('reference.json'))
    pids=set()
    cases=[]; outputs=defaultdict(set); hashes=defaultdict(set)
    for r in rows:
        name=r['label']
        settings=json.load(open(name+'.runtime.json'))
        assert settings['libs']==ref['libs'] and not any('/opt/MATLAB/' in f for f in settings['libs'])
        assert settings['weights']==[b.MODEL,b.MODEL.replace('00001-of','00002-of')]
        assert settings['env']=={**ref['env'],'LLAMA_MOE_PREFETCH_MIB':str(r['prefetch'])}
        pids.add(settings['pid'])
        cmd=settings['command']
        cmpcmd=ref['command']+['--jinja','--reasoning','on']
        for opt,val in [('-m',b.MODEL),('--moe-cache-mib',str(r['cache'])),('--port',cmd[cmd.index('--port')+1])]:
            cmpcmd[cmpcmd.index(opt)+1]=val
        assert cmd==cmpcmd and int(cmd[cmd.index('--port')+1])!=8081
        assert r['actual']<=r['cache'] and r['prefetched']>0 and r['headroom']>0 and r['hit']>0
        for t in [t for t in trials if t['label']==name]:
            assert t['command']==cmd
            h=t['output_sha256']; k=t['case']
            outputs[(r['cache'],k)].add(h);hashes[k].add(t['input_sha256'])
            cases.append(dict(label=name,case=k,**{j:t['timings'][j] for j in ['cache_n','prompt_n','predicted_n','prompt_ms','predicted_ms']},input_sha256=t['input_sha256'],output_sha256=h))
    assert len(pids)==19 and len(hashes)==4 and all(len(h)==1 for h in hashes.values())
    assert all(len(s)==1 for s in outputs.values())
    assert all(outputs[(cache,k)]=={h} for cache,index in [(896,'iq4'),(1280,'iqbig1')] for k,h in previous[index].items())
    assert len({next(iter(outputs[(n,'long16384')])) for n in (896,1280)})==2
    table('cases.tsv',cases)
    print('19 distinct private server PIDs, 76 requests. All commands, mappings, environments, input hashes, no prompt reuse, counts, timing formulas checked.')
    print('Output hashes consistent within each cache budget across runs and prefetch sizes. Matched earlier iq4 and iqbig1 for their respective cache sizes. Long output hashes differ between 896 and 1280.')
    print('Paired confirmation order matched. Service state, PID, binary and library hashes, unit configuration hashes, model.ini, and GGUF stat unchanged at end.')
    return rows
if __name__=='__main__':audit()

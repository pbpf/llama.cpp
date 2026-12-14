import json,subprocess,hashlib
from pathlib import Path
from blind import pairs,read,plan
def audit():
    subprocess.run(['sha256sum','--check','plan.sha256'],check=True)
    runtime=[]
    for model in ['qk','iq']:
        records=read(model)
        rt=json.loads(Path(model+'.runtime.json').read_text())
        assert len(records)==32
        assert len(rt['weights'])==2
        assert rt['command'][rt['command'].index('-m')+1]==rt['weights'][0]
        assert all(r['variant']==('IQ4_XS' if model=='iq' else 'Q4_K_M') for r in records.values())
        for opt in ['--port','-m']:
            rt['command'][rt['command'].index(opt)+1]='changeme'
        runtime.append({k:rt[k] for k in ('command','env','libs')})
        print(model,len(records),'responses',sum(1 for r in records.values() if r['finish']=='stop'),'natural stops')
    assert runtime[0]==runtime[1]
    data=list(pairs())
    assert len(data)==len(plan)==32
    for j,t,a,b in data:
        for row in [a,b]:
            assert row['seed']==t['body']['seed'] and row['temperature']==t['body']['temperature']
            assert bool(row['reason_chars'])==(t['mode']=='preset'),j
            assert '<think>' not in row['content']
    print('All pairs checked. Same request hashes, input token counts, engine, settings, libraries and environment.')
    before=sorted(Path('.').glob('quality-*.before'))[-1]
    assert before.read_bytes()==before.with_suffix('.after').read_bytes()
    print('Deployment snapshots match.')
if __name__=='__main__':audit()

"""One non-destructive live performance check after installation."""
import time,os,sys,json,subprocess,signal,fcntl
from pathlib import Path
import ab,vision,deploy
D=ab.D
NEW=vision.NAME
os.umask(0o077)
lock=(ab.LOG/'bench.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
live=deploy.inspect_live()
slot=deploy.slots(NEW)[0]
assert slot['is_processing'] is False and slot['n_prompt_tokens']==4096 and slot['id_task']==820
task=slot['id_task']
for i in range(3):
    time.sleep(1)
    deploy.stable(NEW,task)
p=ab.SP/('llama-validation-'+os.urandom(12).hex()+'.bin')
r=deploy.req(NEW,'slots/0?action=save',filename=p.name)
p.chmod(0o600)
assert r['n_saved']==4096 and r['n_written']==p.stat().st_size
port=int(live['cmd'][live['cmd'].index('--port')+1])
reference=json.loads((ab.LOG/'r6V.json').read_text())
rows=[]
gpu=ab.LOG/'installed-fresh.gpu.csv'
fp=gpu.open('w')
mon=subprocess.Popen([ab.SMI,'--query-gpu=memory.used,temperature.gpu','--format=csv,noheader,nounits','-lms','200'],stdout=fp)
try:
    deploy.stable(NEW,task)
    ab.log('saved 4096 idle tokens, refreshing the model worker')
    deploy.req(NEW,'models/unload')
    for _ in range(200):
        if not ab.catalog():break
        time.sleep(.1)
    if not ab.catalog():
        deploy.req(NEW,'models/load')
    for _ in range(250):
        if ab.catalog()=={NEW:'loaded'}:break
        time.sleep(.25)
    fresh=deploy.inspect_live()
    assert fresh['router_pid']==live['router_pid'] and fresh['model_pid']!=live['model_pid']
    (D/'installed-fresh.json').write_text(json.dumps(fresh,ensure_ascii=False,indent=2))
    task=deploy.stable(NEW)
    port=int(fresh['cmd'][fresh['cmd'].index('--port')+1])
    ab.log('new child ready',fresh['model_pid'])
    deploy.req(NEW,'completion',prompt='Count to eight using short words.',n_predict=16,temperature=0,cache_prompt=False,ignore_eos=True)
    task=deploy.stable(NEW)
    for ref in reference['results']:
        name=ref['case']
        url,body=ab.long_case(port,16384,192) if name=='long16384' else ab.chat_case(name,192)
        assert ab.digest(body)==ref['input_sha256']
        body['model']=NEW
        deploy.stable(NEW,task)
        res=ab.request(8081,url,body,timeout=230)
        t=res['timings']
        task=deploy.stable(NEW)
        assert t['prompt_n']==ref['timings']['prompt_n'] and t['cache_n']==0 and t['predicted_n']==192 and not t.get('draft_n',0)
        out=ab.digest(res.get('choices',res.get('content')))
        row=dict(case=name,output_sha256=out,match=out==ref['output_sha256'],timings=t,pp=1000*t['prompt_n']/t['prompt_ms'],tg=191000/t['predicted_ms'])
        ab.log(name,round(row['pp'],3),round(row['tg'],3),'same output',row['match'])
        rows.append(row)
finally:
    mon.terminate();mon.wait(timeout=6);fp.close()
    peak=max([int(x.split(',')[0])for x in gpu.read_text().splitlines()if x.split(',')[0].isdigit()]or [0])
    deploy.stable(NEW,task)
    deploy.restore(NEW,p,4096)
    assert deploy.slots(NEW)[0]['n_prompt_tokens']==4096
    p.unlink()
    ab.log('GPU peak',peak)
    (D/'production-fresh.json').write_text(json.dumps(dict(alias=NEW,peak=peak,results=rows),indent=2))

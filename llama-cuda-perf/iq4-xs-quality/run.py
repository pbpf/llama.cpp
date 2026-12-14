from pathlib import Path
import sys, os,json,hashlib,shutil,time,subprocess,datetime,signal,re
from threading import Thread, Event
from urllib.error import HTTPError
import benchmark as b
def load(p):return json.loads(Path(p).read_text())
def hashbody(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def read_result(path):
    if not path.exists(): return {}
    return {(r['mode'],r['case']):r for r in map(json.loads,path.read_text().splitlines())}
def stamp():
    return datetime.datetime.now().isoformat(timespec='seconds')
def run(model):
    assert model in ('qk','iq')
    plan=load('plan.json')
    typ='Q4_K_M' if model=='qk' else 'IQ4_XS'
    rt=load('../iq4-xs-ab/'+model+'1.runtime.json')
    files=[e['path'] for e in load('metadata.json')[typ]['shards']]
    smi=shutil.which('nvidia-smi')
    assert b.production_is_idle() and b.gpu_memory(smi)<110
    port=b.port_number()
    cmd=list(rt['command'])
    cmd[cmd.index('--port')+1]=str(port)
    if '--jinja' not in cmd:cmd.append('--jinja')
    assert cmd[cmd.index('-m')+1]==files[0]
    assert not any(a in cmd for a in ('--reasoning-budget','--reasoning','--agent'))
    env=rt['env'];assert all(k not in env for k in ('LD_PRELOAD','LD_LIBRARY_PATH','TG_FIXED_INPUT'))
    results=Path(model+'.jsonl')
    done=read_result(results)
    current=[item for item in plan if (item['mode'],item['case']) not in done]
    if not current: return
    stop=Event()
    with open(model+'.server.log','a') as log:
        start=time.monotonic()
        server=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            Thread(target=b.watch_production,args=(server,stop),daemon=True).start()
            b.wait_ready(server,port)
            folder=Path('/proc')/str(server.pid)
            libs=b.verify_libraries(server,Path(cmd[0]))
            weights=sorted(set(line.split()[-1] for line in (folder/'maps').read_text().splitlines() if line.endswith('.gguf')))
            assert sorted(files)==weights
            assert rt['libs']==libs
            assert (folder/'cmdline').read_text().strip('\0').split('\0')==cmd
            assert dict(v.split('=',1) for v in (folder/'environ').read_text().strip('\0').split('\0'))==env
            Path(model+'.runtime.json').write_text(json.dumps(dict(command=cmd,env=env,weights=weights,libs=libs,pid=server.pid),indent=2))
            print(stamp(),model,'ready',round(time.monotonic()-start,2),'s',len(current),'requests',flush=True)
            for j,item in enumerate(current):
                if not b.production_is_idle():raise RuntimeError('router busy')
                mode,name,body=item['mode'],item['case'],item['body']
                st=time.monotonic()
                Path('running.txt').write_text(f'{stamp()} {model} {mode} {name}\n')
                try:res=b.request(port,'v1/chat/completions',body,timeout=1450)
                except HTTPError as exc:
                    print(exc.read().decode()[:600],flush=True);raise
                choice=res['choices'][0]; msg=choice['message']
                content=msg.get('content') or ''
                reason=msg.get('reasoning_content') or ''
                if '<think>' in content:
                    if '</think>' in content:
                        reason,content=content.split('</think>',1)
                    else:reason,content=content,''
                ts=res['timings']
                assert ts['cache_n']==0 and ts.get('draft_n',0)==0
                record=dict(variant=typ,case=name,mode=mode,category=item['category'],temperature=body['temperature'],seed=body['seed'],request_sha256=hashbody(body),prompt_tokens=res['usage']['prompt_tokens'],completion_tokens=res['usage']['completion_tokens'],finish=choice['finish_reason'],reason_chars=len(reason),content=content.strip(),elapsed=round(time.monotonic()-st,3))
                with results.open('a') as o:print(json.dumps(record,ensure_ascii=False),file=o,flush=True)
                print(stamp(),model,mode,name,record['finish'],f"{record['prompt_tokens']}+{record['completion_tokens']}",'answer_chars',len(record['content']),record['elapsed'],'s',flush=True)
        finally:
            stop.set()
            if server.poll() is None:
                server.terminate()
                try:server.wait(timeout=25)
                except subprocess.TimeoutExpired:server.kill();server.wait()
if __name__=='__main__':run(sys.argv[1])

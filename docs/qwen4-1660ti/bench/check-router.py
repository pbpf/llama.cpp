import ab,vision,subprocess,json,os,sys
from pathlib import Path
D=ab.D
vision.PORT=ab.port_number()
opts=[str(D/'install-tree/bin/llama-server'),'--models-preset',str(D/'install-tree/model.ini'),'--models-max','1','--port',str(vision.PORT),'--host','127.0.0.1','--jinja','--agent']
orig={x['id']for x in ab.request(8081,'models')['data']}
with (D/'logs/preflight-router.log').open('w') as fp:
    p=subprocess.Popen(opts,cwd=D,env=ab.clean_environment(),stdout=fp,stderr=fp)
    try:
        ab.wait_ready(p,vision.PORT)
        models={x['id']:x for x in ab.request(vision.PORT,'models')['data']}
        print('ui',vision.verify_ui(),'presets',len(models),'aliases',models[vision.NAME]['aliases'])
        assert ab.ALIAS in models[vision.NAME]['aliases']
        assert orig-{ab.ALIAS} == set(models)-{vision.NAME}
        assert all(x['status']['value']=='unloaded' for x in models.values())
        (D/'logs/preflight-models.json').write_text(json.dumps(sorted(models.keys())))
    finally:
        p.terminate()
        p.wait(timeout=10)

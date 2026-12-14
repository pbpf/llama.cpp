from pathlib import Path
import sys,os,json,subprocess,time,configparser,io
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,str(Path('../iq4-xs-quality').resolve()))
import benchmark as b
alias=b.ALIAS
def presets(port):
    r=b.request(port,'v1/models',timeout=5)['data']
    result={}
    for m in r:
        cfg=configparser.ConfigParser(interpolation=None)
        cfg.read_string(m['status']['preset'])
        result[m['id']]=dict(cfg[m['id']])
    return result
def verify():
    port=b.port_number()
    ref=json.loads(Path('../iq4-xs-quality/iq.runtime.json').read_text())
    cmd=['/opt/llama/bin/llama-server','--models-preset',str(Path('model.ini.new').resolve()),'--models-max','1','--port',str(port),'--host','127.0.0.1','--jinja','--agent']
    prev=presets(8081)
    with Path('isolated-router.log').open('w') as log:
        p=subprocess.Popen(cmd,env=ref['env'],stdout=log,stderr=subprocess.STDOUT)
        try:
            for attempt in range(100):
                if p.poll()!=None:raise RuntimeError('isolated router start failed')
                try:
                    if b.request(port,'health',timeout=2)['status']=='ok':break
                except OSError:pass
                time.sleep(.15)
            current=presets(port)
            assert all(t['status']['value']=='unloaded' for t in b.request(port,'v1/models')['data'])
            assert sorted(current)==sorted(prev)
            for key in prev:
                delta={k:(prev[key].get(k),current[key].get(k)) for k in prev[key].keys()|current[key].keys() if prev[key].get(k)!=current[key].get(k)}
                print(key,delta)
                if key==alias:
                    assert set(delta)=={'model','reasoning'} and current[key]['reasoning']=='on'
                    assert current[key]['model']==str(Path('/opt/llama/lib/llama.cpp/models')/Path(ref['weights'][0]).name)
                else:assert not delta
            for k,v in [('old',prev),('new',current)]:
                Path('presets.'+k+'.json').write_text(json.dumps(v,indent=2,sort_keys=True)+'\n')
        finally:
            p.terminate()
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:p.kill();p.wait()
if __name__=='__main__':verify()

from pathlib import Path
from urllib.parse import urlencode
import os, json, subprocess, sys, time, fcntl, shutil, datetime
import benchmark as b
os.chdir(Path(__file__).parent)
def states():
    return {m['id']:m['status']['value'] for m in b.request(8081,'v1/models',timeout=6)['data']}
def state():
    s=states()
    return {m:v for m,v in s.items() if v!='unloaded'}
def quiet():
    slots=b.request(8081,'slots?'+urlencode({'model':b.ALIAS}),timeout=6)
    return bool(slots) and all(t['is_processing']==False for t in slots)
def wait_for(expected,seconds):
    for _ in range(seconds*2):
        if state()==expected: return
        time.sleep(.5)
    raise RuntimeError('Timeout, current router state '+str(state()))
def snapshot(path):
    subprocess.run(['bash','record.sh'],stdout=Path(path).open('xb'),check=True)
def restore():
    if state():print('Router already active, leaving it alone',state(),flush=True); return
    print('Restoring idle IQ4_XS on router',flush=True)
    print(b.request(8081,'models/load',{'model':b.ALIAS},timeout=490),flush=True)
    wait_for({b.ALIAS:'loaded'},480)
def main():
    lock=open('../tg-vram-study/bench.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert sys.argv[1]=='--allow-idle-unload'
    tag=datetime.datetime.now().strftime('%H%M%S')
    def read_plan(file):
        items=Path(file).read_text().splitlines()
        assert len(items)==len(set(items))>0
        for i in items:
            import re
            assert re.fullmatch('[a-z0-9]+-[0-9]{3,4}-[0-9]{2}-[a-z0-9]+',i)
            assert not Path(i+'.monitor').exists(),i
        return items
    subprocess.run(['sha256sum','--quiet','-c','tiles.sha256'],check=True)
    items=read_plan(sys.argv[2])
    snapshot(tag+'.before')
    assert Path(tag+'.before').read_bytes()==Path('initial.snapshot').read_bytes()
    s=state()
    Path(tag+'.router-start').write_text(json.dumps(s))
    print('Router initially',s,flush=True)
    if s:
        assert s=={b.ALIAS:'loaded'},'Another model is using the router'
        for i in range(3):
            if i:time.sleep(1)
            assert state()==s and quiet(),'A request is active. No model has been unloaded.'
    off=False
    try:
        if s:
            answer=b.request(8081,'models/unload',{'model':b.ALIAS},timeout=45)
            off=answer.get('success',False)
            assert off
            wait_for({},30)
        while items:
            i=items.pop(0)
            assert not state()
            for _ in range(60):
                if b.gpu_memory(shutil.which('nvidia-smi'))<=110:break
                time.sleep(.25)
            print(datetime.datetime.now().isoformat(timespec='seconds'),i,flush=True)
            Path('current.txt').write_text(i+'\n')
            if i.startswith('profile-'):
                subprocess.run(['bash','profile.sh',str(Path(i.split('-')[-1])/'bin/llama-server'),i,'long16384'],check=True,stdout=Path(i+'.trace.log').open('w'),stderr=subprocess.STDOUT)
            else:
                subprocess.run(['python3','-Bu','observe-tiles.py',i],check=True)
            if not items and Path('next.txt').is_file():
                items=read_plan('next.txt')
                Path('next.txt').rename(i+'.next')
            if Path('finish-after-run').exists():break
    finally:
        if off:restore()
        snapshot(tag+'.after')
        print('Router end',state(),b.request(8081,'health',timeout=5),flush=True)
        assert Path(tag+'.before').read_bytes()==Path(tag+'.after').read_bytes()
        print('Deployment, model files and service PID unchanged',flush=True)
if __name__=='__main__':main()

"""Install a tested IQ4_XS package while retaining the previous release."""
from pathlib import Path
from hashlib import file_digest
from urllib.request import Request
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

here=Path(__file__).resolve().parent
lab=here.parent
sys.path.insert(0,str(lab/'deploy-iq4-policy'))
import service as svc
sys.path.insert(0,str(lab/'iq4-pp305'))
import importlib.util
spec=importlib.util.spec_from_file_location('perf',lab/'iq4-pp305/benchmark.py')
perf=importlib.util.module_from_spec(spec)
spec.loader.exec_module(perf)
os.chdir(here)
os.umask(0o077)

install_root=Path('/opt/llama')
unit_config=svc.base/svc.service
old=here/'previous'
new=here/'candidate'
expected_model=svc.alias

def sha(p):
    with Path(p).open('rb') as f:
        return file_digest(f,'sha256').hexdigest()

def write_json(name,data):
    Path(name).write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')

def manifest(folder,name):
    Path(name).write_text(''.join(f'{sha(p)}  {p.relative_to(here)}\n' for p in sorted(folder.rglob('*')) if p.is_file()))
    svc.run('sha256sum','--quiet','-c',name)

def assert_config(release):
    assert svc.samefile(svc.ini,release/'model.ini')
    assert svc.samefile(unit_config,old/svc.service)
    paths={p.name for p in svc.dropdir.glob('*.conf')}
    assert paths=={p.name for p in (old/svc.dropdir.name).glob('*.conf')}
    assert all(svc.samefile(svc.dropdir/k,old/svc.dropdir.name/k) for k in paths)
    assert metadata()['weights']==weight_files()

def weight_files():
    return [[str(p),p.stat().st_ino,p.stat().st_size,p.stat().st_mtime_ns] for p in svc.weights('new')]

def metadata():
    return json.loads(Path('release.json').read_text())

def stage(label):
    s=lab/'iq4-pp305'
    label_phase,limit,staging,variant=label.split('-')
    limit=int(limit)
    assert not label_phase.startswith(('fixed','probe','profile')) and staging=='32'
    r=json.loads((s/(label+'.runtime.json')).read_text())
    with (s/'benchmarks.jsonl').open() as stream:
        matches=[r for r in map(json.loads,stream) if r['label']==label]
    assert [x['case'] for x in matches]==['copy','original','sampling','long16384']
    assert all(x['timings']['predicted_n']==192 and x['timings']['cache_n']==0 for x in matches)
    assert matches[-1]['timings']['prompt_n']==16384
    assert r['command'][r['command'].index('--threads')+1]=='6'
    package=s/variant
    assert Path(r['command'][0]).resolve()==(package/'bin/llama-server').resolve()
    assert not old.exists() and not new.exists()
    old.mkdir();new.mkdir()
    shutil.copytree(install_root/'bin',old/'bin')
    shutil.copytree(svc.dropdir,old/svc.dropdir.name)
    shutil.copy2(unit_config,old/svc.service)
    shutil.copy2(svc.ini,old/'model.ini')
    (old/'lib').mkdir();(new/'lib').mkdir()
    for p in (install_root/'lib').glob('*.so*'):
        assert not p.is_symlink()
        if p.is_file():shutil.copy2(p,old/'lib'/p.name)
    assert (old/'bin/llama-server').read_bytes()==(package/'bin/llama-server').read_bytes()
    changed=[]
    for src in sorted((package/'lib').glob('lib*.so.*')):
        if src.is_symlink():continue
        p=install_root/'lib'/src.name
        assert p.is_file() and not p.is_symlink()
        if sha(src)==sha(p):continue
        assert src.name in ('libllama.so.1.1.1','libggml-cpu.so.1.2.0','libggml-cuda.so.1.2.0')
        assert len({(install_root/'lib'/n).stat().st_ino for n in aliases(src.name)})==1
        changed.append(src.name)
        shutil.copy2(src,new/'lib'/src.name)
    assert changed
    assert all(p.is_file() and not p.is_symlink() for p in svc.weights('new'))
    assert len(weight_files())==2
    prior=svc.presets(8081)
    write_json('presets.old.json',prior)
    assert prior[expected_model]['moe-cache-mib']=='1280'
    prior[expected_model]['moe-cache-mib']=str(limit)
    write_json('presets.new.json',prior)
    before,after=svc.ini.read_text().split('['+expected_model+']')
    assert after.count('moe-cache-mib = 1280\n')==1 and before.count('1280 MiB 专家缓存')==1
    before=before.replace('1280 MiB 专家缓存',f'{limit} MiB 专家缓存')
    after=after.replace('moe-cache-mib = 1280\n',f'moe-cache-mib = {limit}\n')
    (new/'model.ini').write_text(before+'['+expected_model+']'+after)
    write_json('release.json',{'label':label,'budget':limit,'changed':changed,'weights':weight_files(),
                              'reference':{v['case']:v['output_sha256'] for v in matches}})
    manifest(old,'backup.sha256')
    manifest(new,'candidate.sha256')
    shutil.copy2(s/(variant+'.patch'),here/'release.patch')
    assert_config(old)

def aliases(name):
    root=name.split('.so')[0]+'.so'
    return name,root+'.1',root

def verify_files(release):
    p=install_root/'bin/llama-server'
    assert svc.samefile(p,old/'bin/llama-server')
    for file in metadata()['changed']:
        original=release/'lib'/file
        items=[install_root/'lib'/n for n in aliases(file)]
        assert all(svc.samefile(p,original) for p in items)
        assert len({p.stat().st_ino for p in items})==1
    assert_config(release)

def switch(target):
    assert svc.property_value('ActiveState') in ('inactive','failed')
    lib=install_root/'lib'
    with tempfile.TemporaryDirectory(dir=lib,prefix='.iq4-final-') as stage:
        tmp=Path(stage)
        for file in metadata()['changed']:
            f=tmp/file
            shutil.copy2(target/'lib'/file,f)
            with open(f,'rb') as stream:os.fsync(stream.fileno())
            for name in aliases(file)[1:]:
                os.link(f,tmp/name)
        for file in metadata()['changed']:
            for name in aliases(file):
                os.replace(tmp/name,lib/name)
    svc.fsync_dir(lib)
    if not svc.samefile(svc.ini,target/'model.ini'):
        content=(target/'model.ini').read_bytes()
        with svc.ini.open('r+b') as f:
            assert f.write(content)==len(content)
            f.truncate()
            f.flush()
            os.fsync(f.fileno())
    verify_files(target)

def inspect(release):
    verify_files(release)
    router=int(svc.property_value('MainPID'))
    pid,=svc.children(router)
    router_info=svc.inspect(router)
    worker_info=svc.inspect(pid)
    args=(svc.proc(pid)/'cmdline').read_text().strip('\0').split('\0')
    budget=metadata()['budget'] if release==new else 1280
    for flag,value in {'--ctx-size':'131072','--batch-size':'2048','--ubatch-size':'512','--parallel':'1','--spec-type':'none',
        '--threads':'6','--threads-batch':'8','--moe-cache-mib':str(budget),'--moe-cache-cpu-share':'0.9',
        '--reasoning':'on','--cache-type-k':'q8_0','--cache-type-v':'q8_0','--poll':'1','--poll-batch':'1'}.items():
        assert args[args.index(flag)+1]==value,flag
    maps=svc.proc(pid).joinpath('maps').read_text()
    assert sorted({l.split()[-1] for l in maps.splitlines() if l.endswith('.gguf')})==[str(w) for w in svc.weights('new')]
    with perf.OPENER.open(Request('http://127.0.0.1:8081/',headers={'Accept':'text/html','Accept-Encoding':'gzip'}),timeout=8) as response:
        assert response.status==200 and response.headers.get_content_type()=='text/html'
    assert svc.request('health')['status']=='ok'
    write_json('runtime-'+release.name+'.json',dict(router=router,worker=pid,cmd=args,router_info=router_info,worker_info=worker_info,
        budget=budget,weights=weight_files(),health='ok',web=200))
    return pid,args

def smoke():
    test=json.loads((lab/'deploy-iq4-policy/smoke.json').read_text())
    result=svc.request('v1/chat/completions',test['body'],timeout=450)
    out=result['choices'][0]
    assert out['finish_reason']=='stop'
    assert bool((out['message'].get('reasoning_content') or '').strip())
    assert json.loads(out['message']['content'])==test['reference']
    write_json('smoke-result.json',dict(default_reasoning=True,finish='stop',answer=test['reference'],usage=result['usage']))

def production_speed(args):
    worker_port=int(args[args.index('--port')+1])
    svc.wait_idle()
    warmup=svc.request('completion',dict(model=expected_model,prompt='Count to eight using short words.',n_predict=16,
                                      temperature=0,cache_prompt=False,ignore_eos=True),timeout=180)
    assert warmup['timings']['predicted_n']==16
    checks=[]
    for case,n in [('copy',440),('original',69),('sampling',69),('long16384',16384)]:
        svc.wait_idle()
        path,payload=perf.long_case(worker_port,n,192) if case=='long16384' else perf.chat_case(case,192)
        payload['model']=expected_model
        response=svc.request(path,payload,timeout=300)
        t=response['timings']
        assert t['prompt_n']==n and t['predicted_n']==192 and t.get('draft_n',0)==0 and t['cache_n']==0
        from hashlib import sha256
        h=sha256(json.dumps(response.get('choices',response.get('content')),sort_keys=True).encode()).hexdigest()
        checks.append(dict(case=case,timings=t,output_sha256=h,same_as_private=h==metadata()['reference'][case]))
        write_json('production-speed.json',checks)
        print(case,round(t['prompt_per_second'],2),round(t['predicted_per_second'],2),checks[-1]['same_as_private'],flush=True)

def install(rollback=False):
    target,backup=(old,new) if rollback else (new,old)
    svr_version,prior=('old','new') if rollback else ('new','old')
    for manifest_name in ('backup.sha256','candidate.sha256'):
        svc.run('sha256sum','--quiet','-c',manifest_name)
    verify_files(backup)
    assert svc.presets(8081)==json.loads(Path('presets.'+prior+'.json').read_text())
    svc.wait_idle()
    svc.system('stop',svc.service)
    try:
        switch(target)
        svc.start(svr_version)
        inspect(target)
        smoke()
    except BaseException:
        svc.log('Restoring previous release')
        svc.system('stop',svc.service)
        switch(backup)
        svc.start(prior)
        inspect(backup)
        raise
    svc.log('Installed and checked',target.name)
    if not rollback:
        # Start timing with a fresh expert cache, just like the private runs.
        svc.wait_idle()
        assert svc.request('models/unload',{'model':expected_model},timeout=45).get('success')
        deadline=time.monotonic()+40
        while svc.states()[expected_model]!='unloaded':
            assert time.monotonic()<deadline
            time.sleep(.25)
        svc.start(svr_version)
        _,args=inspect(target)
        production_speed(args)
        inspect(target)

if __name__=='__main__':
    lock=svc.acquire(Path.home()/'.local/state/llama.cpp/install.lock')
    bench=svc.acquire(lab/'tg-vram-study/bench.lock')
    if sys.argv[1]=='apply':
        stage(sys.argv[2])
        install()
    elif sys.argv[1]=='rollback':
        install(rollback=True)
    elif sys.argv[1]=='verify':
        inspect(new)
    else:
        raise ValueError(sys.argv[1])

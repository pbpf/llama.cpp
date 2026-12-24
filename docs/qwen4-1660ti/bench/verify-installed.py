"""Read-only verification of the deployed build and its rollback snapshot."""
from pathlib import Path
import hashlib, json, subprocess, re
import ab,deploy
D=ab.D
deploy.verify(deploy.PRE,deploy.before)
deploy.verify(deploy.T,deploy.after)
assert deploy.sha(deploy.DROP)==deploy.sha(D/'98-v120-fusion.conf')
assert not list(ab.SP.glob('llama-validation-*.bin')) and not list(ab.SP.glob('llama-ab-*.bin')) and not list(ab.SP.glob('llama-upgrade-*.bin'))
print('Original and installed manifests checked',len(deploy.before),len(deploy.after))
count=0
for path in sorted((deploy.T/'bin').iterdir()):
    out=subprocess.check_output(['ldd',str(path)],env=ab.clean_environment(),text=True,stderr=subprocess.STDOUT)
    assert all(x not in out for x in ['not found','/opt/MATLAB',str(D)]),path
    for line in out.splitlines():
        if re.match(r'\s*lib(ggml|llama|mtmd)',line):
            lib=Path(line.split('=>',1)[1].strip().split()[0]).resolve()
            assert lib.parent==deploy.T/'lib',lib
    count+=1
print('Verified installed executables',count)
r=deploy.inspect_live()
s=deploy.slots(vision_name:=r['alias'])[0]
print(vision_name,r['compatibility_alias'],r['ui'],r['modalities'],r['gpu'])
print('Router PID',r['router_pid'],'worker PID',r['model_pid'],'slot processing',s['is_processing'],'context',s['n_ctx'],'tokens',s.get('n_prompt_tokens'))
print('Service',deploy.ctl('is-active',deploy.UNIT),'restarts',deploy.ctl('show',deploy.UNIT,'-p','NRestarts','--value'))
for f in ('production-speed','production-fresh'):
    z=json.loads((D/(f+'.json')).read_text())
    assert len(z['results'])==4
    row=z['results'][-1]
    print(f,round(row['pp'],2),round(row['tg'],2),z['peak'],'matches',sum(x['match']for x in z['results']))
print('Installation verified')

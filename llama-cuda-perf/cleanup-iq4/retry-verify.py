from archive import *
d=root/'llama-111'
v=Path.cwd()/'verify2.git'
assert v.is_dir()
assert not Path('remote.ok').exists()
assert set(git(d,'rev-list','--all').splitlines())==set(info.values())
# Seed ONLY the two untouched upstream releases to avoid re-fetching their vocabulary data.
s=sp.check_output(['git','-C',str(d),'pack-objects','--stdout','--revs'],input=('\n'.join(info.values())+'\n').encode())
sp.run(['git','-C',str(v),'index-pack','--stdin'],input=s,check=True)
(v/'shallow').write_text('\n'.join(info.values())+'\n')
for k,sha in info.items():git(v,'update-ref','refs/heads/seed/'+k,sha)
for z in json.load(open('archive.json')).values():
    if sp.run(['git','-C',str(v),'cat-file','-e',z['sha']],capture_output=True).returncode==0:raise RuntimeError('unexpected local candidate')
# Ask for two levels, so that the two known parents can be negotiated.
src=Path('archive.py').read_text().replace("'--depth=1'","'--depth=2'").replace('timeout=200','timeout=600')
exec(compile(src,'archive.py','exec'),globals())
verify()

from pathlib import Path
import sys,os,json,subprocess as sp,hashlib,stat,shutil
os.chdir(Path(__file__).resolve().parent)
root=Path.cwd().parents[1]
url='git@github.com:pbpf/llama.cpp.git'
env=dict(os.environ,GIT_SSH_COMMAND='ssh -o UserKnownHostsFile='+str(Path.cwd().parent/'deploy-vram-poll1/github.known_hosts')+' -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15',GIT_AUTHOR_NAME='pbpf',GIT_AUTHOR_EMAIL='6541871+pbpf@users.noreply.github.com',GIT_COMMITTER_NAME='pbpf',GIT_COMMITTER_EMAIL='6541871+pbpf@users.noreply.github.com')
def git(d,*args,tmp=False,raw=False):
    e=env.copy()
    if tmp:e['GIT_INDEX_FILE']=str(Path.cwd()/(Path(d).name+'.index'))
    a=sp.check_output(['git','-C',str(d),*args],env=e,timeout=200)
    return a if raw else a.decode().strip()
def digest(f):return hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
extra=['autoresearch-dashboard.md','autoresearch.jsonl','autoresearch.md','autoresearch.sh','bench-ab.sh','build.sh','experiments/worklog.md','model.ini.bak-20261210','speed-server.sh','sweep.sh']
info={'llama-110':'b1b770d90d94cad9e9ea5b993bdbc383a522fb28','llama-111':'1579b02545274244eb159d204218d8dfab37baf0'}
def inspect(k):
    d=root/k
    assert d.resolve()==d and git(d,'rev-parse','HEAD')==info[k]
    assert git(d,'diff','--name-only','HEAD')=='common/speculative.cpp' and not git(d,'diff','--cached','--name-only')
    assert not git(d,'stash','list')
    other=git(d,'ls-files','--others','--directory').splitlines()
    allow=['build-cuda/']+(['build/','build-lto/','build-mmq/','gguf-py/gguf/__pycache__/'] if k=='llama-111' else [])
    files=['common/speculative.cpp']+(extra if k=='llama-111' else [])
    assert set(other)==set(allow+['experiments/' if f.startswith('experiments/') else f for f in files[1:]]),other
    if k=='llama-111':assert sorted((d/'experiments').rglob('*'))==[d/'experiments/worklog.md']
    for f in files:
        assert (d/f).is_file() and not (d/f).is_symlink()
        if f.endswith('.sh'):sp.run(['bash','-n',d/f],check=True)
    git(d,'diff','--check')
    return {f:digest(d/f) for f in files}
def prepare():
    meta={}
    for k,base in info.items():
        d=root/k;files=inspect(k);ref='refs/heads/archive/'+k
        git(d,'read-tree',base,tmp=True)
        git(d,'add','-f','--',*files,tmp=True)
        tree=git(d,'write-tree',tmp=True)
        assert sorted(git(d,'diff','--name-only',base,tree).splitlines())==sorted(files)
        for f in files:
            assert git(d,'cat-file','blob',tree+':'+f,raw=True)==(d/f).read_bytes()
        desc='Archive '+k+' n-gram diagnostics'+(' and CPU MoE benchmark scripts and results' if k=='llama-111' else '')
        sha=git(d,'commit-tree',tree,'-p',base,'-m',desc,'-m','Assisted-by: Codex')
        meta[k]=dict(ref=ref,sha=sha,tree=tree,parent=base,files=files)
        print(k,sha,tree,'files',len(files),flush=True)
    with open('archive.json','x') as f:json.dump(meta,f,indent=2)
def push():
    meta=json.load(open('archive.json'))
    d=root/'llama-111'
    assert not git(d,'ls-remote',url,*[v['ref']for v in meta.values()])
    print(git(d,'push','--atomic',url,*[v['sha']+':'+v['ref']for v in meta.values()]))
def verify():
    meta=json.load(open('archive.json'))
    v=Path.cwd()/'verify2.git'
    if not v.exists():git('.','init','--bare',str(v))
    git(v,'fetch','--no-tags','--depth=1',url,*[q['ref']+':'+q['ref']for q in meta.values()])
    for k,z in meta.items():
        assert inspect(k)==z['files']
        assert git(v,'rev-parse',z['ref'])==z['sha']
        assert git(v,'rev-parse',z['ref']+'^{tree}')==z['tree']
        for p,h in z['files'].items():
            assert hashlib.sha256(git(v,'cat-file','blob',z['sha']+':'+p,raw=True)).hexdigest()==h
        print('remote read-back ok',k,len(z['files']),z['sha'])
    git(v,'fsck','--full','--no-dangling')
    Path('remote.ok').write_text(digest(Path('archive.json'))+'\n')
if __name__=='__main__':
    for arg in sys.argv[1:]:{'prepare':prepare,'push':push,'verify':verify}[arg]()

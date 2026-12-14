import subprocess as sp,os,sys,stat,hashlib,shutil,json
from pathlib import Path
root=Path(__file__).resolve().parent.parent
os.chdir(root)
up=root.parent/'llama-upstream-20261210'
fork=root/'llama.cpp-qwen4-1660ti'
old='7de1119facdc7d8184594929e9182774beaf16c4'
head='0eb81ea9042cf0c3f62b26565283dd688bca5851'
def sh(*a):return sp.check_output(a,text=True).strip()
def g(d,*a):return sh('git','-C',d,*a)
def sha(p):return hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()
def size(p):return int(sh('du','-s','-B1',p).split()[0])
def check():
    assert g(fork,'rev-parse','HEAD')==head and g(fork,'rev-parse','origin/qwen4-1660ti-poll1')==head
    assert not g(fork,'status','--porcelain')
    assert g(up,'rev-parse','HEAD')==old and g(fork,'rev-parse',old+'^{tree}')==g(up,'rev-parse','HEAD^{tree}')
    g(fork,'merge-base','--is-ancestor',old,head)
    assert g(up,'status','--porcelain','--untracked-files=no')==''
    assert g(up,'stash','list')==''
    assert set(g(up,'ls-files','--others','--directory').splitlines()) <= {'build-sm75/','gguf-py/gguf/__pycache__/','local-results/'}
    assert g(up,'ls-files','local-results')==''
    p=up/'local-results/backup-b1b770d'
    sp.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=p,check=True)
    print('verified rollback archive and clean upstream tree',old,flush=True)
    assert g(up,'hash-object',p/'llama-b1b770d.tar')=='b02b7f2c61177ae49ac71160d3ca0630d61ee176'
    a=root/'deploy-vram-poll1'
    for name in ['staged','stage-before-check']:
        q=a/name
        records={r.split()[1]:r.split()[0] for r in (a/'release.sha256').read_text().splitlines()}
        print(name,'extra or different', [str(x.relative_to(q)) for x in q.rglob('*') if x.is_file() and sha(x)!=records.get(str(x.relative_to(q)))][:5])
    for q in [root/'tg-vram-stream',root/'baseline',root/'tg-adaptive-rank',root/'tg-k-scales',root/'tg-shared']:
        print(q.name,[str(x.relative_to(q)) for x in q.rglob('*') if x.is_file() and not x.is_symlink() and sha(x)!=records.get(str(x.relative_to(q)))][:6])
    print('backup blob matched',flush=True)
if __name__=='__main__':check()

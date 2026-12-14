from pathlib import Path
import json,subprocess,hashlib,os,sys
os.chdir(Path(__file__).resolve().parent)
def digest(a):return hashlib.sha256(Path(a).read_bytes()).hexdigest()
def verify(end=False):
    paths=sorted(Path('.').glob('*.before'))
    for p in paths:
        assert p.read_bytes()==Path('initial.snapshot').read_bytes()
        if end or p.with_suffix('.after').exists():assert p.read_bytes()==p.with_suffix('.after').read_bytes()
    for name in ['method.sha256','teams.sha256']:
        subprocess.run(['sha256sum','--quiet','-c',name],check=True)
    for patch in ['iq4-guard.patch','iq4-winblend.patch']:
        subprocess.run(['git','-C','../llama.cpp-qwen4-1660ti','apply','--check',str(Path(patch).resolve())],check=True)
    prod=Path('/opt/llama')
    libs=[p.relative_to('base') for p in Path('base/lib').glob('*.so.*') if not p.is_symlink()]+[Path('bin/llama-server')]
    for f in libs:
        assert digest(prod/f)==digest(Path('base')/f)==digest(Path('sham')/f),f
        for cand in ['guard','winblend']:
            file=Path(cand)/f
            assert not file.is_symlink() and file.resolve().is_relative_to(Path(cand).resolve())
            assert (digest(prod/f)!=digest(file))==(f.name in {'libggml-cpu.so.1.2.0','libllama.so.1.1.1'}),f
    print('checked',len(libs),'ELF files. Re-link control identical. guard, winblend: only libllama and libggml-cpu differ.')
    from analyze import readfile
    rows=readfile('benchmarks.jsonl')
    base=readfile('../iq4-xs-cache/benchmarks.jsonl')
    hashes={}
    for r in base+rows:
        assert hashes.setdefault(r['case'],r['input_sha256'])==r['input_sha256']
    print('all input digests identical per case across previous cache study and this experiment.')
    names={r['label'] for r in rows}
    for n in names:
        v=json.loads(Path(n+'.runtime.json').read_text())
        a=v['command'];e=v['env']
        assert a[a.index('--threads-batch')+1]=='8'
        assert a[a.index('--threads')+1]==e['GGML_CPU_SINGLE_TOKEN_EXPERT_THREADS']
        assert a[a.index('--ctx-size')+1]=='131072'
        assert a[a.index('--ubatch-size')+1]=='512'
        assert a[a.index('--reasoning')+1]=='on'
        assert a[a.index('--poll')+1]=='1'
        assert all(not p.startswith('/opt/') for p in v['libs'])
        assert v['weights']==[str(prod/'lib/llama.cpp/models'/Path(w).name) for w in json.loads(Path('reference.json').read_text())['weights']]
        assert all(Path(q).is_file() and not Path(q).is_symlink() for q in v['weights'])
    print('verified runtime metadata for',len(names),'private launches')
    if end:
        assert all(sum(r['label']==n for r in rows)==4 for n in names)
        assert subprocess.check_output(['bash','record.sh'])==Path('initial.snapshot').read_bytes()
        print('verified all suite start and end snapshots and current installation')
if __name__=='__main__':verify('--end' in sys.argv)

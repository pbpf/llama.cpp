from analyze import *
import hashlib, os
base=Path('../iq4-policy/benchmarks.jsonl')
references={r['case']:r for r in readfile(base) if r['label']=='finalsix1-1280-32-guard'}
stats={}
for r in readfile('benchmarks.jsonl'):
    k=r['label']
    ref=references[r['case']]
    assert r['input_sha256']==ref['input_sha256'],k
    assert r['timings']['prompt_n']==ref['timings']['prompt_n']
    runtime=json.loads(Path(k+'.runtime.json').read_text())
    cmd=runtime['command']
    for a,v in [('--ctx-size','131072'),('--ubatch-size','512'),('--threads-batch','8'),('--threads','6'),
                ('--moe-cache-mib',k.split('-')[1]),('--poll','1'),('--reasoning','on'),('--spec-type','none')]:
        assert cmd[cmd.index(a)+1]==v,k
    private=Path(cmd[0]).parent.parent
    assert all('/opt/MATLAB/' not in p and not p.startswith('/opt/llama/lib/') for p in runtime['libs'])
    assert all(Path(p).is_relative_to(private) or not any(x in Path(p).name for x in ['llama','ggml','mtmd'])
               for p in runtime['libs'])
    assert len(runtime['weights'])==2 and all(Path(x).parent==Path('/opt/llama/lib/llama.cpp/models') for x in runtime['weights'])
    stats.setdefault(k,[]).append((r['case'],r['output_sha256']==ref['output_sha256']))
for k,rows in stats.items():
    if len(rows)==4:
        print(k,sum(v for _,v in rows),'of 4 outputs identical', [n for n,v in rows if not v])
for path in Path('.').glob('*.after'):
    assert path.read_bytes()==Path('initial.snapshot').read_bytes(),path
    assert path.with_suffix('.before').read_bytes()==path.read_bytes()
print('Verified paired benchmark inputs, actual process arguments, private dependencies and service snapshots.')

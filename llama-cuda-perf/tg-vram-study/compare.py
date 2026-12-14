from pathlib import Path
import csv,json,re,sys,statistics,hashlib
here=Path(__file__).resolve().parent
ref={r['case']:r for r in csv.DictReader(open(here.parent/'tg-rank-new/core.tsv'),delimiter='\t') if r['run']=='core-B3'}
def score(label):
    rt=json.loads((here/f'{label}.runtime.json').read_text())
    cmd=rt['command']
    assert all(cmd[cmd.index(a)+1]==v for a,v in {'--ctx-size':'131072','--batch-size':'2048','--ubatch-size':'512','--moe-cache-mib':'896','--moe-cache-cpu-share':'0.9','--threads':'8','--cache-type-k':'q8_0','--cache-type-v':'q8_0','--spec-type':'none','--parallel':'1'}.items())
    first=Path(cmd[cmd.index('-m')+1])
    second=Path('/opt/llama/models')/first.name.replace('00001-of','00002-of')
    assert sorted(rt['weights'])==sorted([str(first.resolve()),str(second)])
    assert len(rt['weights'])==2
    old='before-tg-adaptive-rank' in str(first)
    assert ('old' in label)==old
    assert rt['env']['GGML_COMPACT_INDEXER']=='1'
    assert rt['env']['LLAMA_MOE_CACHE_ADAPTIVE']=='1'
    assert not any('/opt/MATLAB/' in l or '/opt/llama/lib/' in l for l in rt['libs'])
    log=(here/(label+'.server.log')).read_text()
    assert 'CUDA error' not in log and 'out of memory' not in log and '893.18 MiB for 19216.00 MiB' in log
    rows=[r for r in map(json.loads,(here/'benchmarks.jsonl').read_text().splitlines()) if r['label']==label]
    assert list(ref)==[r['case'] for r in rows],(label,[r['case'] for r in rows])
    match=0
    for r in rows:
        t=r['timings']
        p=ref[r['case']]
        assert t['predicted_n']==192 and t.get('draft_n',0)==0 and t['prompt_n']==int(p['prompts']) and t['cache_n']==0
        match+=int(r['output_sha256']==p['output'])
    pp=t['prompt_per_second'];tg=t['predicted_per_second']
    elapsed=[int(i) for i in Path(label+'.thermal').read_text().split()]
    freemib=int(re.findall(r'GTX 1660 Ti\).*?5929 = +(\d+)',log)[-1])
    pref=re.findall(r'prefetched ([0-9.]+) MiB',log)
    mem=max(int(i.split(',')[0]) for i in Path(label+'.gpu.log').read_text().splitlines())
    temp=None;net=None
    if Path(label+'.monitor').exists():
        samples=list(csv.DictReader(open(label+'.monitor'),delimiter=' '))
        temp=max(int(t['cpu_C']) for t in samples)
        net=round((int(samples[-1]['net_rx'])-int(samples[0]['net_rx']))/1e6)
    return dict(label=label,weight='old' if old else 'new',pp=round(pp,3),tg=round(tg,3),over=pp>260 and tg>30,matched=match,peak=mem,free=freemib,compute=float(re.findall(r'CUDA0 compute buffer size =\s+([0-9.]+)',log)[0]),prefetched_MiB=float(pref[0]) if pref else 0,throttle_ms=elapsed[3]-elapsed[1],temp=temp,net_MB=net,pin_decode=bool(r['pin_decode']),spin=rt['env'].get('GOMP_SPINCOUNT','default'),poll=cmd[cmd.index('--poll')+1] if '--poll' in cmd else '50',batch_threads=cmd[cmd.index('--threads-batch')+1] if '--threads-batch' in cmd else '8')
if __name__=='__main__':
    data=[score(n) for n in sys.argv[1:]]
    for x in data: print(*x.values())
    if len(data)>1:
        with Path('runs.tsv').open('w') as f:
            w=csv.DictWriter(f,delimiter='\t',fieldnames=data[0].keys());w.writeheader();w.writerows(data)
    assert all(x['matched']==4 for x in data)

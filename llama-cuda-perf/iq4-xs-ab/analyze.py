import re,sys,hashlib,json,csv,statistics
from pathlib import Path
from collections import defaultdict
labels=sys.argv[1:] or ['qk1','iq1','iq2','qk2']
def load(p):
    return json.loads(Path(p).read_text())
def write(name,data):
    with open(name,'w') as f:
        w=csv.DictWriter(f,delimiter='\t',fieldnames=data[0].keys(),lineterminator='\n')
        w.writeheader(); w.writerows(data)
def cmdkey(c):
    cmd=list(c)
    for flag in ['-m','--port']:cmd[cmd.index(flag)+1]='-'
    return cmd
meta=load('metadata.json')
reference=load('../tg-vram-study/poll1-new2.runtime.json')
ref={r['case']:r for r in map(json.loads,Path('../tg-vram-study/benchmarks.jsonl').read_text().splitlines()) if r['label']=='poll1-new2'}
rows=list(map(json.loads,Path('benchmarks.jsonl').read_text().splitlines()))
trials=[];measurements=[]
for label in labels:
    model='IQ4_XS' if label.startswith('iq') else 'Q4_K_M'
    rt=load(f'{label}.runtime.json')
    cmd=rt['command']
    assert cmd[0]=='/opt/llama/bin/llama-server'
    budget=1280 if label.startswith('iqbig') else 896
    expected=list(reference['command'])
    expected[expected.index('--moe-cache-mib')+1]=str(budget)
    assert cmdkey(cmd)[1:]==cmdkey(expected)[1:]
    assert rt['env']==reference['env']
    assert sorted(rt['weights'])==sorted(p['path'] for p in meta[model]['shards'])
    assert all('/opt/MATLAB/' not in p for p in rt['libs'])
    assert all(Path(p).parent==Path('/opt/llama/lib') for p in rt['libs'] if Path(p).name.startswith(('libllama','libggml','libmtmd')))
    assert any('/usr/local/cuda-13.0/' in p for p in rt['libs'])
    assert rt['libs']==load('qk1.runtime.json')['libs']
    log=Path(label+'.server.log').read_text()
    assert not re.search('CUDA error|out of memory|failed to allocate',log,re.I)
    def get(p):return float(re.findall(p,log)[-1])
    cache=get(r'MoE cache size =\s*([0-9.]+) MiB')
    host=get(r'MoE cache size =\s*[0-9.]+ MiB for ([0-9.]+) MiB')
    modelgpu=get(r'CUDA0 model buffer size =\s+([0-9.]+) MiB')
    compute=get(r'CUDA0 compute buffer size =\s+([0-9.]+) MiB')
    hits=get(r'ubatch <= 8:.*?hit rate = ([0-9.]+)%')
    pref=get(r'prefetched ([0-9.]+) MiB')
    assert budget-16<cache<=budget and pref>0
    if budget!=896:model+='-1280'
    actual=[r for r in rows if r['label']==label]
    assert list(ref)==[r['case'] for r in actual]
    replies=list(map(json.loads,Path(label+'.responses.jsonl').read_text().splitlines()))
    assert len(replies)==len(actual)==4
    for r,p in zip(actual,replies):
        case=r['case'];t=r['timings'];base=ref[case]; response=p['response']
        assert case==p['case'] and t==response['timings']
        assert t['prompt_n']==base['timings']['prompt_n'] and t['predicted_n']==192 and t['cache_n']==0 and t.get('draft_n',0)==0
        assert abs(t['prompt_n']*1000/t['prompt_ms']-t['prompt_per_second'])<.001
        assert abs(191000/t['predicted_ms']-t['predicted_per_second'])<.001
        h=hashlib.sha256(json.dumps(response.get('choices',response.get('content')),sort_keys=True).encode()).hexdigest()
        assert h==r['output_sha256']
        measurements.append(dict(label=label,model=model,case=case,pp_n=t['prompt_n'],out_n=t['predicted_n'],pp_ms=t['prompt_ms'],tg_ms=t['predicted_ms'],pp=t['prompt_per_second'],tg=t['predicted_per_second'],total_s=(t['prompt_ms']+t['predicted_ms'])/1000,wall_s=r['wall_s'],hash=h,same_as_Q4_reference=h==base['output_sha256']))
    peak=max(int(x.split(',')[0]) for x in Path(label+'.gpu.log').read_text().splitlines())
    mon=list(csv.DictReader(open(label+'.monitor'),delimiter=' '))
    t=measurements[-1]
    trials.append(dict(run=label,model=model,pp=round(t['pp'],3),tg=round(t['tg'],3),sec=round(t['total_s'],3),idle=r['gpu_idle_mib'],peak=peak,model_MiB=modelgpu,expert_MiB=cache,host_MiB=host,compute_MiB=compute,ubatch_le_8_hit_pct=hits,prefetch_MiB=pref,load=round(r['load_s'],2),max_cpu_C=max(int(x['cpu_C']) for x in mon),throttle_last6_ms=int(mon[-1]['pkg_ms'])-int(mon[-7]['pkg_ms']),same_Q4=sum(x['same_as_Q4_reference'] for x in measurements[-4:])))
    io=[int(m.get('read_bytes',-1)) for m in mon if int(m.get('read_bytes',-1))>=0]
    faults=[int(m.get('major_faults',-1)) for m in mon if int(m.get('major_faults',-1))>=0]
    trials[-1].update(cache_budget_MiB=budget,disk_total_MiB=round(io[-1]/2**20,2) if io else None,disk_measured_MiB=round((io[-1]-io[0])/2**20,2) if io else None,major_faults_measured=faults[-1]-faults[0] if faults else None,mean_io_pressure_tg=round(statistics.mean(float(m['io_pressure10s']) for m in mon[-7:-1]),2))
    print(*trials[-1].values())
summary=[]
for case in ['long16384','short',*list(ref)[:3],'all']:
    for model in ['Q4_K_M','IQ4_XS','IQ4_XS-1280']:
        rr=[r for r in measurements if r['model']==model and (case=='all' or case==r['case'] or (case=='short' and r['case']!='long16384'))]
        if not rr:continue
        pp=sum(x['pp_n'] for x in rr)*1000/sum(x['pp_ms'] for x in rr)
        tg=len(rr)*191000/sum(x['tg_ms'] for x in rr)
        seconds=statistics.mean(x['total_s'] for x in rr)
        summary.append(dict(case=case,model=model,n=len(rr),pp=pp,tg=tg,mean_s=seconds))
        if model=='Q4_K_M':p0,g0,s0=pp,tg,seconds
        elif any(x['model']=='Q4_K_M' for x in summary):print(case,model,f'PP {p0:.3f} -> {pp:.3f} ({(pp/p0-1)*100:+.2f}%), TG {g0:.3f} -> {tg:.3f} ({(tg/g0-1)*100:+.2f}%), total {s0:.3f} -> {seconds:.3f} s')
write('trials.tsv',trials);write('cases.tsv',measurements);write('summary.tsv',summary)

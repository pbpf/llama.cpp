from pathlib import Path
import json, re, statistics as st, os, csv, sys, collections
os.chdir(Path(__file__).resolve().parent)
def readfile(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
def one(pattern,s):
    match=re.search(pattern,s)
    return float(match[1]) if match else -1
def data():
    old={r['case']:r['output_sha256'] for r in readfile('../iq4-policy/benchmarks.jsonl') if r['label']=='finalsix1-1280-32-guard'}
    samples=readfile('benchmarks.jsonl')
    refs={}
    groups={}
    for r in samples:groups.setdefault(r['label'],[]).append(r)
    for n,rows in groups.items():
        if len(rows)<4:continue
        assert [r['case'] for r in rows]==['copy','original','sampling','long16384']
        for r in rows:
            assert r['input_sha256']==refs.setdefault(r['case'],r['input_sha256'])
            assert r['timings']['cache_n']==0 and r['timings']['predicted_n']==192 and r['timings'].get('draft_n',0)==0
        r=rows[-1]; t=r['timings']; phase,cache,prefetch,run=n.split('-')
        pp=16384000/t['prompt_ms'];tg=191000/t['predicted_ms']
        assert abs(pp-t['prompt_per_second'])<.001 and abs(tg-t['predicted_per_second'])<.001
        assert int(r['command'][r['command'].index('--moe-cache-mib')+1])==int(cache)
        server=Path(n+'.server.log').read_text()
        actual=one(r'CUDA0 MoE cache size =\s+([\d.]+)',server)
        hit=one(r'ubatch <= 8:.*hit rate = ([\d.]+)%',server)
        assert actual>0 and int(cache)-5<actual<=int(cache)
        uploaded=one(r'ubatch <= 8:.*uploaded = ([\d.]+)',server)
        fetched=one(r'prefetched ([\d.]+) MiB',server)
        g=[line.strip().split(',') for line in Path(n+'.gpu.log').read_text().splitlines() if len(line.split(','))==5]
        mem=max(int(s[0]) for s in g)
        temp=max(int(s[3]) for s in g)
        guard=6144-215-mem
        m=[list(map(float,line.split())) for line in Path(n+'.monitor').read_text().splitlines()[1:] if len(line.split())==9]
        window=[s for s in m if r['case_start']<=s[-1]<=r['case_end'] and s[6]>=0]
        tgwin=[s for s in window if s[-1]>=r['case_end']-t['predicted_ms']/1000-.5]
        if not window or not tgwin:continue
        assert not any(bad.lower() in server.lower() for bad in ['out of memory','failed to allocate','failed to instantiate','cuda error:','cudaMalloc failed','GGML_ASSERT('])
        yield dict(label=n,phase=re.sub(r"[0-9]+$","",phase),variant=run,threads=r["expert_threads"],digest=r["output_sha256"][:12],cache=int(cache),prefetch=int(prefetch),pp=pp,tg=tg,both=int(pp>305 and tg>35),worst_pct=100*(min(pp/305,tg/35)-1),
           server_s=(t['prompt_ms']+t['predicted_ms'])/1000,MiB=mem,headroom=guard,actual=actual,hit=hit,uploaded=uploaded,prefetched=fetched,
           same=sum(old[v['case']]==v['output_sha256'] for v in rows),same16k=int(r['output_sha256']==old['long16384']),
           cpu_C=max(s[1] for s in window),gpu_C=temp,load=r['load_s'],throttle_ms=tgwin[-1][3]-tgwin[0][3],read_MiB=(window[-1][6]-window[0][6])/2**20,
           faults=window[-1][7]-window[0][7],pressure=st.mean(v[4] for v in tgwin),pp_ms=t['prompt_ms'],tg_ms=t['predicted_ms'])
def grouped(rows):
    configs={}
    for row in rows:configs.setdefault((row['phase'],row['variant'],row['threads'],row['cache'],row['prefetch']),[]).append(row)
    for (phase,variant,threads,cache,prefetch),q in configs.items():
        n=len(q)
        yield dict(phase=phase,variant=variant,threads=threads,cache=cache,prefetch=prefetch,n=n,both=sum(v['both'] for v in q),pp=16384000*n/sum(v['pp_ms'] for v in q),tg=191000*n/sum(v['tg_ms'] for v in q),
               pp_min=min(v['pp'] for v in q),pp_max=max(v['pp'] for v in q),tg_min=min(v['tg'] for v in q),tg_max=max(v['tg'] for v in q),MiB=max(v['MiB'] for v in q),
               headroom=min(v['headroom'] for v in q),avg_s=st.mean(v['server_s'] for v in q),hit=st.mean(v['hit'] for v in q))
def table(file,rows):
    if not rows:return
    with open(file,'w') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),delimiter='\t')
        writer.writeheader()
        for r in rows:writer.writerow({k:round(v,4) if isinstance(v,float) else v for k,v in r.items()})
if __name__=='__main__':
    rows=list(data())
    table('trials.tsv',rows)
    table('summary.tsv',list(grouped(rows)))
    table('confirm.tsv',list(grouped([r for r in rows if r['phase'].startswith('final')])))
    for row in rows:
        print('{label:20} PP {pp:6.2f} TG {tg:5.2f} pass {both} GPU {MiB} hit {hit:5.2f} same {same} disk {read_MiB:.1f} CPU {cpu_C:.0f} Tthr {throttle_ms:.0f}ms'.format(**row))

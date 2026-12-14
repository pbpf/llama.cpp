"""Audit common settings, runtime library and model paths, outputs, and paired timings."""
import csv,json,math,sys,re
from pathlib import Path
from collections import defaultdict
root=Path(__file__).resolve().parent
lab=root.parent
env=json.load(open(lab/'deploy-tg-direct-dma/verify-production.json'))['tuning_environment']
keys=['copy','original','sampling','long16384']
groups={'core':'core-A3 core-B3 core-B4 core-A4','screen':'screen-A2 screen-C1 screen-C2 screen-A3','twin':'twin-C1 twin-A1'}
packages={'A':'tg-k-scales','B':'tg-adaptive-rank','C':'tg-adaptive-pair'}
def info(name):
    raw=json.load(open(name+'.runtime.json'))
    group,arm=name.split('-')
    path=lab/packages[arm[0]]
    assert raw['command'][0]==str(path/'bin/llama-server')
    assert str(path/'lib/libllama.so.1.1.1') in raw['libs']
    assert not any('/opt/llama/lib/' in l or '/opt/MATLAB/' in l for l in raw['libs'])
    assert raw['weights']==[str(f.resolve()) for f in sorted((root/'model').glob('*.gguf'))]
    expected={'PATH':'/usr/local/cuda-13.0/bin:/usr/bin:/bin','HOME':'/home/benchmark','LANG':'C.UTF-8',**env}
    if group!='clean':expected['LLAMA_MOE_CACHE_TRACE']=str(root/(name+'.routes'))
    if arm[0]!='A':expected['LLAMA_MOE_CACHE_ADAPTIVE']='1'
    assert expected==raw['env'],raw['env']
    cmd=raw['command'][1:].copy()
    cmd[cmd.index('--port')+1]='PORT'
    for opt,v in [('--moe-cache-mib','896'),('--moe-cache-cpu-share','0.9'),('--ctx-size','131072'),('--threads','8'),('--parallel','1'),('--cache-type-k','q8_0'),('--cache-type-v','q8_0'),('--spec-type','draft-mtp' if group in ('screen','twin','repeat') else 'none')]:
        assert cmd[cmd.index(opt)+1]==v
    return cmd
def collect(group,names):
    ds=[]
    common=None
    for name in names:
        arm=name.split('-')[1][0]
        model=info(name)
        if common is None:common=model
        assert model==common,name
        trials=[r for r in map(json.loads,open('benchmarks.jsonl')) if r['label']==name]
        expected=keys[:3] if group in ('screen','check') else keys
        assert [r['case'] for r in trials]==expected
        with open(name+'.decisions.tsv') as f:
            events=list(csv.DictReader(f,delimiter='\t'))
        lines=Path(name+'.server.log').read_text()
        assert 'CUDA error' not in lines and 'out of memory' not in lines
        th=[int(x) for x in Path(name+'.thermal').read_text().splitlines()]
        assert len(th)==2
        for t,case,n in zip(trials,expected,[440,69,69,16384]):
            m=t['timings']
            assert m['predicted_n']==192 and m['cache_n']==0 and m['prompt_n']==n and t['case']==case
            assert math.isclose(m['predicted_per_second']*m['predicted_ms']/1000,191,abs_tol=1e-4)
            event=next(r for r in events if r['case']==case and r['policy']==arm)
            row={k:int(v) for k,v in event.items() if k not in ('run','policy','case')}
            row.update(run=name,case=case,arm=arm,generated=192,tg=m['predicted_per_second'],pp=m['prompt_per_second'],ms=m['predicted_ms'],pp_ms=m['prompt_ms'],prompts=n,draft=m.get('draft_n',0),accepted=m.get('draft_n_accepted',0),gpu_MiB=t['gpu_mib'],throttle_run=th[1]-th[0],output=t['output_sha256'])
            ds.append(row)
    return ds
def agg(rows):
    def total(k):return sum(r[k] for r in rows)
    return dict(tg=1000*total('steps')/total('ms'),pp=1000*total('prompts')/total('pp_ms'),seconds=(total('ms')+total('pp_ms'))/1000,hit=100*total('hits')/(total('hits')+total('cpu')+total('upload')),weighted=100*total('weighted_hits')/total('choices'),cpu=total('cpu_bytes')/1e6/total('steps'),pcie=total('pcie_bytes')/1e6/total('steps'),share=total('cpu')*100/(total('cpu')+total('upload')),accept=100*total('accepted')/max(1,total('draft')),draft=total('draft'),accepted=total('accepted'),MiB=max(r['gpu_MiB'] for r in rows))
def report(group,names):
    rows=collect(group,names)
    with open(group+'.tsv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    result={}
    for case in list(dict.fromkeys(r['case'] for r in rows))+['all']+['pair'+str(i+1) for i in range(len(names)//2)]:
        if case.startswith('pair'):
            idx=(int(case[4:])-1)*2
            sub=[r for r in rows if r['run'] in names[idx:idx+2]]
        else:
            sub=[r for r in rows if case=='all' or r['case']==case]
        a,b=[agg([r for r in sub if (r['arm']=='A')==v]) for v in [True,False]]
        diff={k:100*(b[k]/a[k]-1) for k in ('tg','pp','cpu','pcie','seconds')}
        for k in ['hit','weighted','accept','share']:diff[k]=b[k]-a[k]
        print(group,case,'%.3f %.3f TG %+.2f%% PP %+.2f%% hit %.2f %.2f (%+.2f pp) cpu %.2f %.2f pcie %.2f %.2f accept %.1f %.1f'%(a['tg'],b['tg'],diff['tg'],diff['pp'],a['hit'],b['hit'],diff['hit'],a['cpu'],b['cpu'],a['pcie'],b['pcie'],a['accept'],b['accept']))
        result[case]=dict(base=a,candidate=b,change=diff)
    Path(group+'.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    for group in sys.argv[1:] or groups:
        report(group,groups[group].split())

"""Compare completed free-generation and teacher-forced trials without dropping stalls."""
import sys,struct,json,math,csv,hashlib,statistics as st,subprocess
from pathlib import Path
from analysis import format_rows,read_runs,table,cases
from traces import load
here=Path(__file__).resolve().parent
lab=here.parent
runs='free-A1 free-B1 free-B2 free-A2 fixed-B1 fixed-A1 fixed-A2 fixed-B2 cool-B1 cool-A1 cool-A2 cool-B2'.split()
prod=lab/'deploy-tg-direct-dma/verify-production.json'
prod_tuning=json.loads(prod.read_text())['tuning_environment']
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def cmd_no_port(cmd):
    c=cmd[1:].copy()
    c[c.index('--port')+1]='PORT'
    return c
def traffic(label,mode):
    data=Path(label+'.input')
    out=subprocess.check_output(['./replay',data],input=str(mode)+' 0 0 0 0 0 0\n',text=True)
    nums=list(map(float,out.split()[7:]))
    assert len(nums)==25
    return [dict(zip(['hits','cpu_MB','pcie_MB','proxy','fills'],nums[i:i+5])) for i in range(0,len(nums),5)]
def read_trial(label):
    mode,arm=label.split('-')
    cand=int(arm.startswith('B'))
    pkg=lab/('tg-adaptive' if cand else 'tg-k-scales')
    meta=json.loads(Path(label+'.runtime.json').read_text())
    libs=meta['libs']
    env=meta['env']
    assert env.get('LLAMA_MOE_CACHE_ADAPTIVE')==('1' if cand else None)
    assert env.get('TG_FIXED_INPUT')==(str(here/'record-A.tokens') if mode=='fixed' else None)
    assert all(env[k]==v for k,v in prod_tuning.items())
    assert 'TG_POLICY' not in env and 'TG_STATS' not in env
    assert env['LLAMA_MOE_CACHE_TRACE']==str(here/(label+'.routes'))
    assert not any('/opt/MATLAB' in l or '/opt/llama/lib' in l for l in libs)
    assert str(pkg/'lib/libllama.so.1.1.1') in libs
    assert meta['command'][0]==str(pkg/'bin/llama-server')
    master=json.loads(Path('record-A.settings.json').read_text())['command']
    assert cmd_no_port(meta['command'])==cmd_no_port(master)
    th=[int(i) for i in Path(label+'.thermal').read_text().splitlines()]
    assert len(th)==2
    trace=traffic(label,cand)
    reference=read_runs()['record-A']
    assert len(read_runs()[label])==4
    for i,r in enumerate(format_rows([label])):
        assert r['case']==cases[i]
        if mode=='fixed' or not cand:
            assert reference[r['case']]['output_sha256']==r['sha256']
        r.update(mode=mode,arm=arm[0],throttle_counter_change=th[1]-th[0])
        r.update(trace[i])
        del r['proxy']
        yield r
def agg(rows):
    result={k:st.harmonic_mean(r[k] for r in rows) for k in ('pp','tg','step')}
    prompts = [440,69,69,16384]
    weight = [prompts[cases.index(r['case'])] for r in rows]
    result['pp']=sum(weight)/sum(w/r['pp'] for w,r in zip(weight,rows))
    result.update({k:st.mean(r[k] for r in rows) for k in ('hits','cpu_MB','pcie_MB','fills','matches','over60')})
    return result
def compare(rows):
    a,b=[agg([r for r in rows if r['arm']==arm]) for arm in 'AB']
    d={k:100*(b[k]/a[k]-1) for k in ('pp','tg','step','cpu_MB','pcie_MB')}
    d['hits']=b['hits']-a['hits']
    return a,b,d
def report(rows):
    output={}
    for mode in ('free','fixed','cool','normal'):
        group=[r for r in rows if r['mode']==mode or (mode=='normal' and r['mode'] in ('free','cool'))]
        if {r['arm'] for r in group}!=set('AB'):continue
        print(mode, 'TG_A/B,%  median step %  PP %   hit A,B,+pp   CPU & PCIe MB A,B')
        for case in cases+['all']:
            subset=[r for r in group if case=='all' or r['case']==case]
            a,b,d=compare(subset)
            print(f"{case:10} {a['tg']:6.3f} {b['tg']:6.3f} {d['tg']:+6.2f} {d['step']:+6.2f} {d['pp']:+6.2f} {a['hits']:5.2f} {b['hits']:5.2f} {d['hits']:+5.2f} {a['cpu_MB']:5.1f} {b['cpu_MB']:5.1f} {a['pcie_MB']:4.1f} {b['pcie_MB']:4.1f}")
            output[mode+'-'+case]={'A':a,'B':b,'change':d}
    return output
if __name__=='__main__':
    names=sys.argv[1:] or runs
    rows=[r for l in names for r in read_trial(l)]
    assert len(rows)==4*len(names)
    result=report(rows)
    if len(sys.argv)==1:
        for step in ('free','fixed','cool'):
            for pair in ('1','2'):
                subset=[r for r in rows if r['mode']==step and r['run'].endswith(pair)]
                print(step,pair,'TG %',round(compare(subset)[-1]['tg'],3))
        Path('outcome.json').write_text(json.dumps(result,indent=2))
        with open('measurements.tsv','w') as f:
            w=csv.DictWriter(f,delimiter='\t',fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

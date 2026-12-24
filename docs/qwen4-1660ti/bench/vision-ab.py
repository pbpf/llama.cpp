"""After the main comparison, isolate the overhead of the CPU projector, same aliases and UI flags."""
import csv, json, sys, subprocess, statistics
from pathlib import Path
from summarize import summary, agg, D, L


def schedule():
    profile=(D/'candidate.txt').read_text().strip()[1:]
    return [(f'r{r}{arm}',arm+profile) for r,order in enumerate(('VF','FV','VF'),6) for arm in order]


def validate():
    base=json.loads((L/'r1F.json').read_text())
    ref=summary(L/'r1F.json')
    rows=[]
    for name,spec in schedule():
        path=L/(name+'.json')
        if not path.exists():
            continue
        j=json.loads(path.read_text())
        if 'pp' not in j:
            continue
        row=summary(path)
        assert row['settings']==name+':'+spec and j['env']==base['env']
        assert j['libs']==base['libs']
        assert [t['input_sha256'] for t in base['results']]==[t['input_sha256'] for t in j['results']]
        assert row['input']==ref['input']
        assert [t['timings']['prompt_n']for t in j['results']]==[440,69,69,16384]
        cmd=j['cmd'].copy()
        if row['mode']=='V':
            assert j['modalities']['vision'] and '--no-mmproj-offload' in cmd
            k=cmd.index('--mmproj')
            assert cmd[k+1].endswith('/mmproj-F16.gguf') and cmd[k+2]=='--no-mmproj-offload'
            del cmd[k:k+3]
        # Each fresh process binds an independent ephemeral loopback port.
        port=cmd.index('--port')+1
        assert 1024<=int(cmd[port])<=65535 and int(cmd[port])!=8081
        cmd[port]=base['cmd'][port]
        assert cmd==base['cmd'], (base['cmd'],cmd)
        row['match4']=sum(a['output_sha256']==b['output_sha256'] for a,b in zip(j['results'],base['results']))
        rows.append(row)
    if not rows:
        return
    with (D/'vision-comparison.tsv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    for arm in 'FV':
        selected=[x for x in rows if x['mode']==arm]
        if selected:
            print(arm,agg(selected),'mean load',round(statistics.mean(x['load'] for x in selected),2),'matches',[x['match4'] for x in selected])
    if '--run' in sys.argv:
        assert len(rows)==len(schedule())


if __name__=='__main__':
    if '--run' in sys.argv:
        assert (D/'fixed.tsv').is_file() and not (L/'STOP').exists()
        pending=[n+':'+spec for n,spec in schedule() if not (L/(n+'.json')).exists()]
        if pending:
            subprocess.run([sys.executable,'-Bu','bench/ab.py',*pending], cwd=D, check=True)
    validate()

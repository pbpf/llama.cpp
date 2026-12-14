"""Summarize complete independent four-prompt trials, keeping each result."""
import csv, json, statistics, sys
from pathlib import Path
from compare import score
from collections import defaultdict
here=Path(__file__).resolve().parent
labels=sys.argv[1:]
series=defaultdict(list)
all_rows=[json.loads(s) for s in Path('benchmarks.jsonl').read_text().splitlines()]
for label in labels:
    rec=score(label)
    rt=json.loads(Path(label+'.runtime.json').read_text())
    records=[r for r in all_rows if r['label']==label]
    last=records[-1]
    t=last['timings']
    assert abs(16384000/t['prompt_ms']-t['prompt_per_second'])<1e-3
    assert abs(191000/t['predicted_ms']-t['predicted_per_second'])<1e-3
    rec['tg_ms']=t['predicted_ms']
    rec['pp_ms']=t['prompt_ms']
    rec['wall_s']=last['wall_s']
    rec['start']=Path(label+'.start').read_text().strip()
    rec['load_s']=round(last['load_s'],3)
    rec['idle_MiB']=last['gpu_idle_mib']
    rec['pkg_last6_ms']=None
    if Path(label+'.monitor').exists():
        mon=list(csv.DictReader(open(label+'.monitor'),delimiter=' '))
        rec['pkg_last6_ms']=int(mon[-1]['pkg_ms'])-int(mon[-7]['pkg_ms'])
    rec['method']=Path(rt['command'][0]).resolve().parents[1].name.removeprefix('tg-vram-')
    assert rec['matched']==4
    series[(rec['method'],rec['weight'],rec['spin'],rec['poll'],rec['batch_threads'],rec['pin_decode'])].append(rec)
with Path('trials.tsv').open('w') as f:
    w=csv.DictWriter(f,delimiter='\t',fieldnames=rec.keys())
    w.writeheader()
    for group in series.values(): w.writerows(group)
with Path('summary.tsv').open('w') as f:
    w=csv.writer(f,delimiter='\t')
    w.writerow('method weight spin poll batch_threads pin_decode n pass pp_pass tg_pass pp_all tg_all pp_min pp_max tg_min tg_max wall_avg'.split())
    for group,rows in series.items():
        n=len(rows)
        pp=[r['pp'] for r in rows]
        tg=[r['tg'] for r in rows]
        wall=[r['wall_s'] for r in rows]
        data=[*group,n,sum(r['over'] for r in rows),sum(p>260 for p in pp),sum(g>30 for g in tg),round(n*16384000/sum(r['pp_ms'] for r in rows),3),round(n*191000/sum(r['tg_ms'] for r in rows),3),min(pp),max(pp),min(tg),max(tg),round(statistics.mean(wall),3)]
        w.writerow(data);print(*data)

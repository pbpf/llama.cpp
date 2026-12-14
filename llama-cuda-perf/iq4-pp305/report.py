from collections import defaultdict
import statistics
from pathlib import Path
from analyze import data, table

def summarize():
    all_rows = list(data())
    groups = defaultdict(list)
    for row in all_rows:
        if row['phase'].startswith('profile'):
            continue
        mode = 'fixed' if row['label'].startswith('fixed') else 'confirm' if row['label'].startswith('final') else 'screen'
        key = (row['variant'], row['cache'], row['prefetch'], row['threads'], mode)
        if row['variant'] == 'tile':
            key = ('tile-' + row['label'].split('-')[0].removeprefix('sixtile'), *key[1:])
        groups[key].append(row)
    results=[]
    for (name,cache,prefetch,threads,mode), rows in groups.items():
        results.append(dict(config=name,mode=mode,threads=threads,expert_MiB=cache,prefetch_MiB=prefetch,n=len(rows),
            both=sum(r['both'] for r in rows),
            pp=16384000*len(rows)/sum(r['pp_ms'] for r in rows),
            tg=191000*len(rows)/sum(r['tg_ms'] for r in rows),
            pp_min=min(r['pp'] for r in rows),tg_min=min(r['tg'] for r in rows),
            pp_max=max(r['pp'] for r in rows),tg_max=max(r['tg'] for r in rows),
            sec=statistics.mean(r['server_s'] for r in rows), peak=max(r['MiB'] for r in rows),
            identical=sum(r['same'] for r in rows)))
    table('pp305.tsv',results)
    for r in sorted(results,key=lambda r:(-r['pp'],-r['tg'])):
        print('{config:12} {mode:7} {threads}t {expert_MiB}/{prefetch_MiB}  {both}/{n}  PP {pp:6.2f} / TG {tg:5.2f}  min {pp_min:.2f}/{tg_min:.2f}  {peak} MiB  hash {identical}'.format(**r))
if __name__=='__main__':summarize()

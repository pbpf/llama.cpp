"""Report raw throughput, median cadence over all decode intervals, prompt timing, cache budget and token agreement."""
import hashlib,json,statistics as st,sys,struct,math
from pathlib import Path
from stats import base_tokens,cases
def read_runs():
    data={}
    for r in map(json.loads,Path('benchmarks.jsonl').read_text().splitlines()):
        data.setdefault(r['label'],{})[r['case']]=r
    return data
def format_rows(names):
    rows=read_runs()
    tape=base_tokens('record-A')
    for label in names:
        data=rows[label]
        timing_file=Path(label+'.tokens.times')
        if not timing_file.exists() or not timing_file.stat().st_size:continue
        ticks=[v for v, in struct.iter_unpack('<q',timing_file.read_bytes())]
        actual=base_tokens(label)
        assert len(ticks)==len(actual)==16+len(data)*192,(label,len(ticks),len(actual))
        offset=16
        for case,r in data.items():
            start=offset; offset+=192
            lat=[(ticks[i]-ticks[i-1])/1e6 for i in range(start+1,offset)]
            assert len(lat)==191
            t=r['timings']
            assert t['cache_n']==0 and t['predicted_n']==192 and t['prompt_n']==[440,69,69,16384][cases.index(case)]
            assert not t.get('draft_n',0)
            aligned=[i for i in range(start,offset) if actual[i]==tape[i]]
            yield dict(run=label,case=case,pp=t['prompt_per_second'],tg=t['predicted_per_second'],
                       step=1000/st.median(lat),p95=sorted(lat)[181],worst=max(lat),over60=sum(y>60 for y in lat),
                       matches=len(aligned),MiB=r['gpu_mib'],sha256=r['output_sha256'])
def table(rows):
    print('run              case           PP      TG    step      p95    max >60ms same MiB     hash')
    for r in rows:
        print('{run:16} {case:10} {pp:7.2f} {tg:7.2f} {step:7.2f} {p95:7.2f} {worst:6.1f} {over60:4d} {matches:4d} {MiB:5d}   {sha256:.10}'.format(**r))
if __name__=='__main__':
    table(format_rows(sys.argv[1:]))

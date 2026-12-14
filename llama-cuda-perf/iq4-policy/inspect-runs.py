from pathlib import Path
import json,os,hashlib,struct,statistics as st
import analyze
def profile():
    groups={}
    rows=analyze.readfile('benchmarks.jsonl')
    for r in rows:groups.setdefault(r['label'],{})[r['case']]=r
    ref=groups['trace-896-32-base']
    b=groups['trace-1280-32-base']
    g=groups['stage-1280-32-guard']
    for name in ('trace-1280-32-base','pre-1280-32-blend','overlap-1280-32-winblend','overlap-1280-36-winblend','probe-1280-32-clocked'):
        assert all(groups[name][k]['output_sha256']==b[k]['output_sha256'] for k in b)
    for n,db in groups.items():
        if len(db)!=4:continue
        if n.startswith('fixed'):
            assert all(db[k]['output_sha256']==ref[k]['output_sha256'] for k in ref)
        if n.endswith('-guard') or n.startswith('fixed'):
            print(n,'same output digests vs 896',sum(r['output_sha256']==ref[k]['output_sha256'] for k,r in db.items()),'vs original guard',sum(r['output_sha256']==g[k]['output_sha256'] for k,r in db.items()))
    files=sorted(Path('.').glob('*.tokens'))
    def load(f):
        raw=f.read_bytes()
        return struct.unpack('<%di'%(len(raw)//4),raw)
    def readtimes(f):
        raw=f.with_suffix('.tokens.times').read_bytes()
        return struct.unpack('<%dq'%(len(raw)//8),raw)
    a=load(Path('trace-896-32-base.tokens'))
    data=[]
    for f in files:
        n=f.stem
        if n not in groups or len(groups[n])<4:continue
        t=load(f)
        assert len(t)==len(a)==784
        x=readtimes(f)[-192:]
        diffs=sorted((r-l)/1e6 for l,r in zip(x,x[1:]))
        assert diffs[0]>0
        data.append(dict(label=n,same_768=sum(u==v for u,v in zip(a[16:],t[16:])),
                   same_16k_192=sum(u==v for u,v in zip(a[-192:],t[-192:])),
                   median_ms=st.median(diffs),p95_ms=diffs[181],max_ms=diffs[-1]))
    analyze.table('token-comparison.tsv',data)
if __name__=='__main__':profile()

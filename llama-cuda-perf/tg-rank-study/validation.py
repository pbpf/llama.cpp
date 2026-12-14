"""Summarize the fixed-input sampler, route and release-library checks."""
from score import *
from stats import base_tokens
def summary(names):
    for run in names:
        if not Path(run+'.input').exists():continue
        seq=base_tokens(run)
        assert len(seq)==784
        libs=read_runs()[run]['copy']['libraries']
        assert all('/opt/MATLAB/' not in f and '/opt/llama/lib/' not in f for f in libs)
        print(run,digest(run+'.tokens')[:14],*[round(row['hits'],2) for row in read_trial(run)],'hits')
def sizes():
    for file in (lab/'tg-k-scales/lib').glob('*.so.*'):
        if file.is_symlink():continue
        other=lab/'tg-adaptive-rank/lib'/file.name
        product=Path('/opt/llama/bin/llama-server').resolve().parents[1]/'lib'/file.name
        assert file.read_bytes()==product.read_bytes()
        if file.read_bytes()!=other.read_bytes():print('changed',file.name)
        assert file.name=='libllama.so.1.1.1' or file.read_bytes()==other.read_bytes()
if __name__=='__main__':
    if len(sys.argv)==1:sizes()
    summary(sys.argv[1:] or runs)

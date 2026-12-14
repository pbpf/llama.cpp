"""Read back our benchmark settings and mapped libraries for each live run."""
from pathlib import Path
import sys,time,json
root=Path.cwd()
def inspect(label):
    saved=Path(label+'.runtime.json')
    if saved.exists():return True
    cfg=Path(label+'.settings.json')
    if not cfg.exists():return False
    args=json.loads(cfg.read_text())['command']
    for file in Path('/proc').glob('[0-9]*/comm'):
        try:
            if file.read_text().strip()!='llama-server':continue
            d=file.parent
            if d.joinpath('cmdline').read_bytes().decode().rstrip('\0').split('\0')!=args:continue
            env=dict(x.split('=',1) for x in d.joinpath('environ').read_bytes().decode().rstrip('\0').split('\0') if '=' in x)
            if not label.startswith('plain-') and not env.get('TG_ACTUAL_SAMPLES','').startswith(str(root / label)):continue
            libs=sorted(set(l.split()[-1] for l in (d/'maps').read_text().splitlines() if '.so' in l and '/' in l))
            if not any('libggml-cuda.so' in l for l in libs):continue
            env={k:v for k,v in env.items() if k.startswith(('GGML_', 'LLAMA_', 'TG_', 'LD_'))}
            saved.write_text(json.dumps(dict(pid=d.name,command=args,env=env,libs=libs),indent=2))
            print('observed',label,d.name,flush=True)
            return True
        except (OSError,ValueError,IndexError):
            continue
    return False
labels=set(sys.argv[1:])
until=time.monotonic()+1000
while labels and time.monotonic()<until:
    for label in list(labels):
        if inspect(label):labels.remove(label)
    if labels:time.sleep(3)
if labels:print('unobserved',labels)

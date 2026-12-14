from pathlib import Path
import time,sys,json,os
label=sys.argv[1]
rt=Path(label+'.runtime.json')
while not rt.exists(): time.sleep(.3)
pid=json.loads(rt.read_text())['pid']
proc=Path('/proc')/str(pid)
freq=list(Path('/sys/devices/system/cpu/cpufreq').glob('policy*/scaling_cur_freq'))
def read():
    usage={}
    for d in (proc/'task').iterdir():
        try:
            t=(d/'stat').read_text().split()
            usage[int(t[0])]=int(t[13])+int(t[14])
        except FileNotFoundError: pass
    return usage
t0=time.monotonic()
prev=read()
t1=t0
print('sec total_pct n_busy cpu_avg_MHz busy_pct')
while proc.exists():
    time.sleep(1)
    try:
        usage=read()
        t=time.monotonic()
        speeds=sorted([round((ticks-prev.get(k,ticks))/(t-t1)*100/os.sysconf('SC_CLK_TCK')) for k,ticks in usage.items()],reverse=True)
        active=[s for s in speeds if s>2]
        mhz=round(sum(int(p.read_text()) for p in freq)/1e3/len(freq))
        print(round(t-t0,1),sum(speeds),len(active),mhz,','.join(map(str,active)),flush=True)
        prev=usage;t1=t
    except FileNotFoundError:break

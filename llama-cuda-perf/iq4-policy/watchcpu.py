from pathlib import Path
import json,time,os
cur=None
f=None
while True:
    try:
        n=Path('current.txt').read_text().strip()
        proc=Path('/proc')/str(json.loads(Path(n+'.runtime.json').read_text())['pid'])
        s=(proc/'stat').read_text().split()
        if cur!=n:
            if f:f.close()
            f=open(n+'.cpu-proc','w')
            print('wall cpu_s last_cpu perf_MHz pkg_C',file=f)
            cur=n
            zones=next(p.parent/'temp1_input' for p in Path('/sys/class/hwmon').glob('hwmon*/name') if p.read_text().strip()=='coretemp')
            fr=sorted(Path('/sys/devices/system/cpu/cpufreq').glob('policy*/scaling_cur_freq'))
        now=time.monotonic()
        hz=os.sysconf('SC_CLK_TCK')
        ticks=(int(s[13])+int(s[14]))/hz
        print(round(now,4),ticks,s[38],round(sum(int(p.read_text()) for p in fr)/len(fr)/1000),int(zones.read_text())//1000,file=f,flush=True)
    except (FileNotFoundError,ValueError,IndexError,OSError):pass
    if Path('done-monitoring').exists():break
    time.sleep(.5)

from pathlib import Path
import time,subprocess,sys,statistics
label=sys.argv[1]
p=Path('/sys/devices/system/cpu')
temps=next(f.parent/'temp1_input' for f in Path('/sys/class/hwmon').glob('hwmon*/name') if f.read_text().strip()=='coretemp')
throttle=list(p.glob('cpu[0-5]/thermal_throttle/core_throttle_count'))
pkg=p/'cpu0/thermal_throttle/package_throttle_count'
freq=list(p.glob('cpu[0-9]*/cpufreq/scaling_cur_freq'))
def clock():return time.monotonic()
def cpu():
    v=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
    return sum(v)-v[3]-v[4],v[4]
def jiffies():
    vv=0
    for f in Path('/proc').glob('[0-9]*/stat'):
        try:
            v=f.read_text()
            if '(llama-server)' in v:vv+=sum(map(int,v.split(') ')[1].split()[11:13]))
        except OSError:pass
    return vv
def sample(f,t):
    while True:
        j=jiffies()
        pressure=float(Path('/proc/pressure/io').read_text().split()[1].split('=')[1])
        cpuj,iow=cpu()
        k=round(statistics.mean(int(x.read_text()) for x in freq)/1000)
        tx=sum(int(r.split(':')[1].split()[0]) for r in Path('/proc/net/dev').read_text().splitlines()[2:] if not r.strip().startswith('lo:'))
        nd=sum(int(l.split()[9]) for l in Path('/proc/diskstats').read_text().splitlines() if l.split()[2] in ('sda','sdb','nvme0n1'))
        print(round(clock()-t,2),int(temps.read_text())/1000,k,int(pkg.read_text()),sum(int(v.read_text()) for v in throttle),cpuj,iow,j,pressure,tx,nd,file=f,flush=True)
        if proc.poll() is not None:break
        time.sleep(1)
with open(label+'.monitor','x') as f:
    print('sec temp MHz pkg_throttle core_throttle cpu iowait llama io_psi rx disk_sectors',file=f)
    t=clock()
    proc=subprocess.Popen(['bash','trace.sh',label,'long16384'])
    sample(f,t)
sys.exit(proc.wait())

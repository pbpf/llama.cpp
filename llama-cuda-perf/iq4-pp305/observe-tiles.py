from pathlib import Path
import sys,subprocess,time,json
label=sys.argv[1]
p=Path('/sys/devices/system/cpu/cpu0/thermal_throttle')
t=next(f.parent/'temp1_input' for f in Path('/sys/class/hwmon').glob('hwmon*/name') if f.read_text().strip()=='coretemp')
def read(p):
    return int(p.read_text().strip())
with open(label+'.monitor','x') as f:
    print('sec cpu_C pkg_count pkg_ms io_pressure10s net_rx read_bytes major_faults monotonic',file=f)
    start=time.monotonic()
    proc=subprocess.Popen(['bash','test-tiles.sh',*sys.argv[1:]])
    while True:
        rx=sum(int(l.split(':')[1].split()[0]) for l in Path('/proc/net/dev').read_text().splitlines()[2:] if not l.strip().startswith('lo:'))
        readbytes=majflt=-1
        try:
            pid=json.loads(Path(label+'.runtime.json').read_text())['pid']
            folder=Path('/proc')/str(pid)
            readbytes=int(next(l.split()[-1] for l in (folder/'io').read_text().splitlines() if l.startswith('read_bytes:')))
            majflt=int((folder/'stat').read_text().split()[11])
        except (OSError, ValueError, IndexError, StopIteration):pass
        print(round(time.monotonic()-start,2), read(t)//1000,read(p/'package_throttle_count'),read(p/'package_throttle_total_time_ms'),float(Path('/proc/pressure/io').read_text().split()[1].split('=')[1]),rx,readbytes,majflt,round(time.monotonic(),4),file=f,flush=True)
        try:sys.exit(proc.wait(timeout=1))
        except subprocess.TimeoutExpired:pass

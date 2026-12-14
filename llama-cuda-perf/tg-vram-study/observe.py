from pathlib import Path
import sys,subprocess,time
label=sys.argv[1]
p=Path('/sys/devices/system/cpu/cpu0/thermal_throttle')
t=next(f.parent/'temp1_input' for f in Path('/sys/class/hwmon').glob('hwmon*/name') if f.read_text().strip()=='coretemp')
def read(p):
    return int(p.read_text().strip())
with open(label+'.monitor','x') as f:
    print('sec cpu_C pkg_count pkg_ms io_pressure10s net_rx',file=f)
    start=time.monotonic()
    proc=subprocess.Popen(['bash','test.sh',*sys.argv[1:]])
    while True:
        rx=sum(int(l.split(':')[1].split()[0]) for l in Path('/proc/net/dev').read_text().splitlines()[2:] if not l.strip().startswith('lo:'))
        print(round(time.monotonic()-start,2), read(t)//1000,read(p/'package_throttle_count'),read(p/'package_throttle_total_time_ms'),float(Path('/proc/pressure/io').read_text().split()[1].split('=')[1]),rx,file=f,flush=True)
        try:sys.exit(proc.wait(timeout=1))
        except subprocess.TimeoutExpired:pass
